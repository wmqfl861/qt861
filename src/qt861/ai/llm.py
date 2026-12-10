"""Every model call goes through here: structured JSON output, cost, and an audit row.

Request rules (Claude API, December 2026):

* the answer is constrained with ``output_config.format`` (a JSON schema), so it always
  parses; ranges are not expressible in the schema and are clamped by the caller;
* no sampling parameters (the current models reject ``temperature``), which is why the
  synthesis takes the median of several samples instead of lowering the temperature;
* depth is set with ``output_config.effort`` where the model supports it; Opus 5.5 and
  Fable 5.2 always think, Opus 4.6 thinks when asked, Haiku 4.5 takes no effort;
* live runs may let the API retry a declined request on Anthropic's recommended fallback
  model (``fallbacks="default"``); replays never do, because a newer fallback model would
  bring hindsight into a clean window. The model that actually answered is recorded;
* a ``refusal`` stop reason or a truncated answer is reported, never parsed as data.

Models of other providers (:mod:`qt861.ai.endpoint`, for example Zhipu GLM-5.4) get the
same request with three differences: no ``output_config.format`` where the model's
endpoint does not take it (the schema goes into the system prompt instead; the two JSON
slips GLM-5.4 makes are mended, see :func:`repair_json`, and an answer that lacks a
required field of content is refused); no effort when it is the model's default; no
thinking parameter for a model that always thinks. Such a model gets more room for its
long answers at effort xhigh or max (:func:`answer_tokens`).

Every call, failed or not, is written to ``llm_calls`` in the research database.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ..clock import to_iso, utc_now
from .endpoint import Endpoint
from .models import MODELS, billing_info, model_info

logger = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
#: Above this ``max_tokens`` the SDK requires streaming.
STREAM_ABOVE = 16_000
#: ``max_tokens`` of the long answers (synthesis, threads, rebuild).
ANSWER_TOKENS = 32_000
#: ... and of a model that always thinks, at effort xhigh or max, where its output limit
#: allows: GLM-5.4 at max spent about 29,000 tokens thinking before a thread update.
DEEP_ANSWER_TOKENS = 64_000


class LLMError(RuntimeError):
    """A model call that produced no usable answer.

    ``kind`` says what a retry can expect: ``"permanent"`` (this request fails again: the
    answer was cut off or the API rejected the request as invalid), ``"transient"`` (it
    may work next time), or ``"systemic"`` (the service, the key or the budget is the
    problem, not this request: nothing should be counted against the request).
    """

    def __init__(self, message: str, *, kind: str = "transient") -> None:
        super().__init__(message)
        self.kind = kind


class LLMRefusal(LLMError):
    def __init__(self, message: str) -> None:
        super().__init__(message, kind="permanent")


#: HTTP statuses that mean "this request is invalid" rather than "the service has a problem".
_PERMANENT_STATUSES = {400, 413, 422}


def _batch_error_kind(error: str | None) -> str:
    """``errored: invalid_request_error: ...`` is this request's fault; an API error,
    a cancelled or an expired batch is not."""
    return "permanent" if (error or "").startswith("errored: invalid_request") else "systemic"


def error_kind(exc: BaseException) -> str:
    """Classify an exception raised by the transport (see :class:`LLMError`)."""
    status = getattr(exc, "status_code", None)
    if status in _PERMANENT_STATUSES:
        return "permanent"
    return "systemic"


@dataclass
class LLMRequest:
    purpose: str
    model: str
    prompt_version: str
    system: str
    #: User content: plain text, or a list of text blocks (to place a cache breakpoint).
    user: str | list[dict]
    schema: dict
    effort: str | None = None
    max_tokens: int = 4096
    thinking_off: bool = False
    custom_id: str | None = None

    def params(self) -> dict:
        info = model_info(self.model)
        content = self.user if isinstance(self.user, list) else [{"type": "text", "text": self.user}]
        system = self.system if info.structured_output else f"{self.system}\n\n{json_instruction(self.schema)}"
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": content}],
        }
        output_config: dict[str, Any] = {}
        if info.structured_output:
            output_config["format"] = {"type": "json_schema", "schema": self.schema}
        if info.effort and self.effort and self.effort != info.default_effort:
            output_config["effort"] = self.effort
        if output_config:
            params["output_config"] = output_config
        if info.thinking == "adaptive":
            params["thinking"] = {"type": "adaptive"}
        elif info.thinking == "default_on" and not self.thinks:
            params["thinking"] = {"type": "disabled"}
        return params

    @property
    def thinks(self) -> bool:
        """Whether the model thinks before answering (thinking counts against ``max_tokens``).
        Switching it off is only honoured up to effort ``high``."""
        thinking = model_info(self.model).thinking
        if thinking == "default_on":
            return not (self.thinking_off and self.effort in (None, "low", "medium", "high"))
        return thinking in ("always", "adaptive")

    def hash(self) -> str:
        blob = json.dumps(self.params(), sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def answer_tokens(model: str, effort: str | None) -> int:
    """``max_tokens`` of a long answer: thinking counts against it, so a model that always
    thinks gets more room at effort xhigh or max, as far as its output limit allows."""
    info = model_info(model)
    if info.thinking == "always" and info.max_output_tokens and (effort or info.default_effort) in ("xhigh", "max"):
        return max(ANSWER_TOKENS, min(DEEP_ANSWER_TOKENS, info.max_output_tokens))
    return ANSWER_TOKENS


def json_instruction(schema: dict) -> str:
    """The answer format, for a model whose endpoint does not take the schema itself."""
    return ("Answer with a single JSON object and nothing else: no text before or after it and no code "
            "fence. Inside text values write quotation marks as “ ” or 「 」, never as the plain \" "
            "character, and close every string and the object. The object must follow this JSON schema, "
            "with every required field present:\n"
            + json.dumps(schema, ensure_ascii=False, separators=(",", ":")))


_FENCE = re.compile(r"^```[a-zA-Z]*\s*(.*?)\s*```$", re.DOTALL)


def parse_answer(text: str) -> Any:
    """The JSON answer, also when a model wrapped it in a code fence or a sentence, or made
    one of the slips :func:`repair_json` mends. Raises :class:`json.JSONDecodeError`."""
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError as first:
        stripped = text.strip()
        fenced = _FENCE.match(stripped)
        if fenced:
            candidate = fenced.group(1)
        else:
            start = stripped.find("{")
            if start < 0:
                raise first from None
            candidate = stripped[start:]
        try:
            return json.loads(candidate, strict=False)
        except json.JSONDecodeError:
            pass
        try:
            data = json.loads(repair_json(candidate), strict=False)
        except json.JSONDecodeError:
            raise first from None
        logger.info("an answer that was not valid JSON was repaired (%s)", first.msg)
        return data


def repair_json(text: str) -> str:
    """Mend the two slips GLM-5.4 makes in about one answer in ten (live run 2026-12-10):
    a plain ``"`` used as a quotation mark inside a text value (``称"远好于"稳定币``), and an
    answer that stops before the closing quote of its last string (``影响中性。`` or
    ``影响中性。}``). Inside a string, a ``"`` counts as its end only where JSON can go on
    after it; any other is escaped. A string still open at the end is closed (a ``}`` or
    ``]`` the model put right after its text is taken as the closing bracket it meant), and
    so is every object and list still open. Text after the outermost value is dropped."""
    out: list[str] = []
    closers: list[str] = []
    in_string = escaped = False
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                if _ends_string(text, i + 1, closers[-1] if closers else ""):
                    in_string = False
                else:
                    out.append("\\")
            out.append(ch)
        else:
            if ch == '"':
                in_string = True
            elif ch in "{[":
                closers.append("}" if ch == "{" else "]")
            elif ch in "}]":
                if not closers or ch != closers[-1]:
                    break
                closers.pop()
                if not closers:
                    out.append(ch)
                    break
            out.append(ch)
        i += 1
    if in_string:
        if escaped:
            out.pop()
        while out and out[-1].isspace():
            out.pop()
        if closers and out and out[-1] == closers[-1]:
            out.pop()
        out.append('"')
    return "".join(out) + "".join(reversed(closers))


def _ends_string(text: str, at: int, closer: str) -> bool:
    """Whether a ``"`` just before ``at`` can end a string: what follows must be the end,
    a bracket, a colon, or a comma that leads to the next key (in an object) or value."""
    rest = text[at:].lstrip()
    if not rest or rest[0] in "}]:":
        return True
    if rest[0] != ",":
        return False
    after = rest[1:].lstrip()
    if not after:
        return True
    if closer == "}":
        return after[0] == '"'
    return after[0] in '"{[-0123456789tfn'


def complete_answer(data: Any, schema: dict) -> list[str]:
    """For a model without structured output: the top-level fields of content that the
    answer lacks. A missing list or nullable field is filled in (``[]``, ``None``), since
    a task may say to leave it empty; nested fields are left to the callers, which
    default what is missing."""
    if not isinstance(data, dict):
        return ["a JSON object"]
    missing = []
    for key in schema.get("required", []):
        if key in data:
            continue
        sub = (schema.get("properties") or {}).get(key, {})
        if sub.get("type") == "array":
            data[key] = []
        elif any(branch.get("type") == "null" for branch in sub.get("anyOf", [])):
            data[key] = None
        else:
            missing.append(key)
    return missing


@dataclass
class LLMResult:
    data: dict | None
    text: str
    model: str
    served_model: str
    stop_reason: str | None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    request_id: str | None = None
    fallback_used: bool = False
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------------------- transport


class AnthropicTransport:
    """The real API (or another service's Anthropic-compatible endpoint, see
    :mod:`qt861.ai.endpoint`). Kept thin so tests can swap in a fake with the same methods."""

    def __init__(self, client=None, *, max_retries: int = 4, endpoint: Endpoint | None = None) -> None:
        self._client = client
        self.max_retries = max_retries
        self.endpoint = endpoint or Endpoint()

    @property
    def client(self):
        """Created on first use, so commands that only estimate costs need no credentials."""
        if self._client is None:
            import anthropic

            options: dict[str, Any] = {"max_retries": self.max_retries}
            if self.endpoint.base_url:
                options["base_url"] = self.endpoint.base_url
            if self.endpoint.api_key:
                # An explicit key: the SDK then reads no Anthropic credential from the environment.
                options["api_key"] = self.endpoint.api_key
                if not self.endpoint.is_anthropic:
                    # The SDK sends the key as a bearer token (as Claude Code does); Zhipu's own
                    # example sends it as x-api-key. Both go, with the same key.
                    options["default_headers"] = {"x-api-key": self.endpoint.api_key}
            elif not self.endpoint.is_anthropic:
                raise RuntimeError(f"no API key for {self.endpoint.host}: set QT861_AI_API_KEY")
            self._client = anthropic.Anthropic(**options)
        return self._client

    def send(self, params: dict, *, fallbacks: bool) -> Any:
        stream = params["max_tokens"] > STREAM_ABOVE
        if fallbacks:
            api = self.client.beta.messages
            extra = {"betas": [FALLBACK_BETA], "fallbacks": "default"}
        else:
            api = self.client.messages
            extra = {}
        if stream:
            with api.stream(**params, **extra) as running:
                return running.get_final_message()
        return api.create(**params, **extra)

    def submit_batch(self, requests: list[tuple[str, dict]]) -> str:
        batch = self.client.messages.batches.create(
            requests=[{"custom_id": custom_id, "params": params} for custom_id, params in requests]
        )
        return batch.id

    def batch_status(self, batch_id: str) -> str:
        return self.client.messages.batches.retrieve(batch_id).processing_status

    def batch_results(self, batch_id: str):
        for item in self.client.messages.batches.results(batch_id):
            result = item.result
            if result.type == "succeeded":
                yield item.custom_id, result.message, None
            else:
                error = getattr(getattr(result, "error", None), "error", None)
                yield item.custom_id, None, (f"{result.type}: {getattr(error, 'type', '') or ''}: "
                                             f"{getattr(error, 'message', '') or ''}")


# ---------------------------------------------------------------------- client


def _text_of(message) -> str:
    return "".join(getattr(block, "text", "") for block in message.content
                   if getattr(block, "type", "") == "text")


def _usage_cost(message, *, batch: bool, requested: str | None = None) -> tuple[dict, float, bool]:
    usage = message.usage
    tokens = {
        "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        "cache_read_tokens": int(getattr(usage, "cache_read_input_tokens", 0) or 0),
        "cache_write_tokens": int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
    }
    iterations = getattr(usage, "iterations", None) or []
    fallback_used = any(getattr(it, "type", "") == "fallback_message" for it in iterations)
    served = getattr(message, "model", None)
    if iterations:
        # Each attempt bills at the rates of the model that ran it; a model missing from
        # the table counts at the highest listed rates (never as free).
        cost = 0.0
        for it in iterations:
            info = billing_info(getattr(it, "model", None) or served)
            cost += info.cost(int(getattr(it, "input_tokens", 0) or 0), int(getattr(it, "output_tokens", 0) or 0),
                              int(getattr(it, "cache_read_input_tokens", 0) or 0),
                              int(getattr(it, "cache_creation_input_tokens", 0) or 0), batch=batch)
    else:
        # ``requested``: no fallback could run, so a name the table does not know (another
        # provider may write its model's name differently) is billed as the model asked for.
        known = MODELS.get(served or "") or MODELS.get((served or "").lower())
        info = known or (MODELS.get(requested) if requested else None) or billing_info(served)
        cost = info.cost(tokens["input_tokens"], tokens["output_tokens"],
                         tokens["cache_read_tokens"], tokens["cache_write_tokens"], batch=batch)
    return tokens, cost, fallback_used


class LLMClient:
    def __init__(
        self,
        research,
        *,
        run_label: str,
        transport=None,
        allow_fallbacks: bool = False,
        now: Callable[[], datetime] = utc_now,
        budget_usd: float | None = None,
        endpoint: Endpoint | None = None,
    ) -> None:
        self.research = research
        self.run_label = run_label
        self.endpoint = endpoint or Endpoint()
        self.transport = transport or AnthropicTransport(endpoint=self.endpoint)
        self.allow_fallbacks = allow_fallbacks
        self._now = now
        self.budget_usd = budget_usd
        self.spent_usd = 0.0
        self._spend_lock = threading.Lock()  # synthesis samples run in parallel

    def _add_spend(self, cost: float) -> None:
        with self._spend_lock:
            self.spent_usd += cost

    def _to_result(self, request: LLMRequest, message, started: float, *, batch: bool,
                   fallbacks: bool = False) -> LLMResult:
        # Without a fallback the model that answered is the one asked for, whatever name
        # the service gives it; with one, an unknown name is billed at the highest rates.
        tokens, cost, fallback_used = _usage_cost(message, batch=batch,
                                                  requested=None if fallbacks else request.model)
        text = _text_of(message)
        return LLMResult(
            data=None, text=text, model=request.model, served_model=getattr(message, "model", request.model),
            stop_reason=getattr(message, "stop_reason", None), cost_usd=cost,
            latency_ms=int((time.monotonic() - started) * 1000),
            request_id=getattr(message, "_request_id", None) or getattr(message, "id", None),
            fallback_used=fallback_used, **tokens,
        )

    def _log(self, request: LLMRequest, result: LLMResult | None, *, ok: bool, error: str | None,
             batch: bool) -> None:
        self.research.log_call(
            created_at=to_iso(self._now()), run_label=self.run_label, purpose=request.purpose,
            model=request.model, served_model=result.served_model if result else None,
            prompt_version=request.prompt_version, request_hash=request.hash(),
            input_tokens=result.input_tokens if result else None,
            output_tokens=result.output_tokens if result else None,
            cache_read_tokens=result.cache_read_tokens if result else None,
            cache_write_tokens=result.cache_write_tokens if result else None,
            cost_usd=result.cost_usd if result else None,
            stop_reason=result.stop_reason if result else None,
            latency_ms=result.latency_ms if result else None, ok=int(ok), error=error,
            request_id=result.request_id if result else None, batch=int(batch),
            output_text=(result.text[:200_000] if result else None),
        )

    def _finish(self, request: LLMRequest, result: LLMResult, *, batch: bool) -> LLMResult:
        self._add_spend(result.cost_usd)
        if result.stop_reason == "refusal":
            self._log(request, result, ok=False, error="refusal", batch=batch)
            raise LLMRefusal(f"{request.purpose}: the model declined (served by {result.served_model})")
        if result.stop_reason == "max_tokens":
            self._log(request, result, ok=False, error="max_tokens", batch=batch)
            raise LLMError(f"{request.purpose}: answer cut off at max_tokens={request.max_tokens}",
                           kind="permanent")
        try:
            data = parse_answer(result.text)
        except json.JSONDecodeError as exc:
            self._log(request, result, ok=False, error=f"invalid JSON: {exc}", batch=batch)
            raise LLMError(f"{request.purpose}: answer is not JSON: {exc}") from exc
        missing = [] if model_info(request.model).structured_output else complete_answer(data, request.schema)
        if missing:
            # The answer ignored the format; a new sample may do better.
            error = f"answer lacks {', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''}"
            self._log(request, result, ok=False, error=error, batch=batch)
            raise LLMError(f"{request.purpose}: {error}")
        result.data = data
        self._log(request, result, ok=True, error=None, batch=batch)
        return result

    def _check_budget(self, extra_usd: float = 0.0) -> None:
        if self.budget_usd is None:
            return
        if self.spent_usd >= self.budget_usd or (extra_usd and self.spent_usd + extra_usd > self.budget_usd):
            raise LLMError(f"budget of {self.budget_usd:.2f} USD for this run is used up "
                           f"({self.spent_usd:.2f} spent" + (f", {extra_usd:.2f} more needed)" if extra_usd else ")"),
                           kind="systemic")

    def _check_endpoint(self, models) -> None:
        refusal = self.endpoint.refusal(models)
        if refusal:
            raise LLMError(refusal, kind="systemic")

    def call(self, request: LLMRequest) -> LLMResult:
        self._check_budget()
        try:
            info = model_info(request.model)
        except KeyError as exc:
            raise LLMError(str(exc), kind="systemic") from None
        self._check_endpoint([request.model])
        params = request.params()
        started = time.monotonic()
        fallbacks = self.allow_fallbacks and info.fallbacks
        try:
            message = self.transport.send(params, fallbacks=fallbacks)
        except Exception as exc:
            self._log(request, None, ok=False, error=f"{type(exc).__name__}: {exc}"[:2000], batch=False)
            raise LLMError(f"{request.purpose}: {type(exc).__name__}: {exc}", kind=error_kind(exc)) from exc
        try:
            result = self._to_result(request, message, started, batch=False, fallbacks=fallbacks)
        except Exception as exc:
            self._log_unreadable(request, message, started, exc, batch=False)
            raise LLMError(f"{request.purpose}: unreadable response: {type(exc).__name__}: {exc}") from exc
        return self._finish(request, result, batch=False)

    def _log_unreadable(self, request: LLMRequest, message, started: float, exc: Exception, *, batch: bool) -> None:
        """Billed but unreadable: keep a record of the call, with its usage and cost when
        those can still be read, so that the spending caps count it."""
        partial = None
        try:
            tokens, cost, fallback_used = _usage_cost(message, batch=batch)
            partial = LLMResult(data=None, text="", model=request.model,
                                served_model=str(getattr(message, "model", None) or request.model),
                                stop_reason=getattr(message, "stop_reason", None), cost_usd=cost,
                                latency_ms=int((time.monotonic() - started) * 1000),
                                request_id=getattr(message, "id", None), fallback_used=fallback_used, **tokens)
            self._add_spend(cost)
        except Exception:  # no usage either: the row still records the call
            pass
        self._log(request, partial, ok=False, error=f"unreadable response: {type(exc).__name__}: {exc}"[:2000],
                  batch=batch)

    # ----------------------------------------------------------------- batches

    def submit_batch(self, requests: list[LLMRequest], *, estimate_usd: float | None = None) -> str:
        """Half-price asynchronous calls (no fallbacks: the Batches API rejects them).

        With a budget, the batch is only sent when its estimated cost still fits: its
        real cost is only known once the results are collected.
        """
        self._check_budget(estimate_usd or 0.0)
        self._check_endpoint([r.model for r in requests])
        if not self.endpoint.supports_batches:
            raise LLMError(f"{self.endpoint.host} has no Message Batches API: use direct calls (--no-batch)",
                           kind="systemic")
        return self.transport.submit_batch([(r.custom_id or r.hash(), r.params()) for r in requests])

    def batch_status(self, batch_id: str) -> str:
        return self.transport.batch_status(batch_id)

    def collect_batch(self, batch_id: str, requests: dict[str, LLMRequest]) -> dict[str, LLMResult | Exception]:
        out: dict[str, LLMResult | Exception] = {}
        for custom_id, message, error in self.transport.batch_results(batch_id):
            request = requests.get(custom_id)
            if request is None:
                continue
            if message is None:
                self._log(request, None, ok=False, error=error, batch=True)
                out[custom_id] = LLMError(error or "batch request failed", kind=_batch_error_kind(error))
                continue
            try:
                result = self._to_result(request, message, time.monotonic(), batch=True)
            except Exception as exc:
                self._log_unreadable(request, message, time.monotonic(), exc, batch=True)
                out[custom_id] = LLMError(f"unreadable response: {exc}")
                continue
            try:
                out[custom_id] = self._finish(request, result, batch=True)
            except LLMError as exc:
                out[custom_id] = exc
        return out


def clamp(value: Any, low: float, high: float, default: float | None = None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return max(low, min(high, number))
