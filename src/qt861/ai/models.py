"""The models the pipeline may use: prices, training cutoffs, request options.

Prices are USD per million tokens (Claude: checked 2026-12-09 against the model
overview). ``training_cutoff`` is the end of the training data, which is what decides the
clean window: a replay is free of memorised hindsight only after this date (plan, "各模型的
干净窗口").

Models of other providers are reached through their Anthropic-compatible endpoint (see
:mod:`qt861.ai.endpoint`); ``provider`` keeps each model on its own service.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelInfo:
    id: str
    input_usd: float
    output_usd: float
    cache_read_usd: float
    training_cutoff: date
    #: Accepts ``output_config.effort``.
    effort: bool
    #: "always": thinking cannot be switched off, omit the parameter;
    #: "default_on": adaptive thinking on unless ``{"type": "disabled"}`` (effort <= high);
    #: "adaptive": send ``{"type": "adaptive"}`` to enable it;
    #: "manual": older models, no thinking unless a token budget is given.
    thinking: str
    #: Server-side refusal fallback (``fallbacks="default"``) is offered for this model.
    fallbacks: bool
    #: Haiku 5.5 charges more once the prompt passes this many tokens.
    long_context_threshold: int | None = None
    long_input_usd: float | None = None
    long_output_usd: float | None = None
    cache_write_multiplier: float = 1.25
    batch_discount: float = 0.5
    #: Who serves the model: "anthropic", or the provider whose endpoint must be set.
    provider: str = "anthropic"
    #: Accepts ``output_config.format`` (a JSON schema the answer is held to). Without it
    #: the schema goes into the system prompt and the answer is checked after parsing.
    structured_output: bool = True
    #: The effort the model uses when none is sent; it is not sent then.
    default_effort: str | None = None
    #: Largest ``max_tokens`` the model takes, where a long answer may use more than the
    #: usual 32,000 (see :func:`qt861.ai.llm.answer_tokens`).
    max_output_tokens: int | None = None

    def cost(self, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0,
             *, batch: bool = False) -> float:
        prompt = input_tokens + cache_read + cache_write
        inp, out = self.input_usd, self.output_usd
        if self.long_context_threshold and prompt > self.long_context_threshold:
            inp, out = self.long_input_usd or inp, self.long_output_usd or out
        total = (input_tokens * inp + output_tokens * out + cache_read * self.cache_read_usd
                 + cache_write * inp * self.cache_write_multiplier) / 1e6
        return total * (self.batch_discount if batch else 1.0)


#: Zhipu bills in CNY: converted at the central parity of 2026-12-07 (100 USD = 670.73 CNY).
CNY_PER_USD = 6.7073

MODELS: dict[str, ModelInfo] = {
    m.id: m
    for m in (
        ModelInfo("claude-fable-5-2", 8.0, 40.0, 0.20, date(2026, 6, 30), True, "always", True),
        ModelInfo("claude-opus-5-5", 4.0, 20.0, 0.20, date(2026, 6, 30), True, "always", True),
        ModelInfo("claude-haiku-5-5", 0.10, 0.50, 0.01, date(2026, 6, 30), True, "default_on", False,
                  long_context_threshold=100_000, long_input_usd=0.50, long_output_usd=2.50),
        ModelInfo("claude-sonnet-5-5", 2.0, 10.0, 0.10, date(2026, 6, 30), True, "always", True),
        # A server-side fallback target of Opus 5.5 and Fable 5.2: priced so that a reply it
        # serves is billed right (training data to May 2026, per its model page).
        ModelInfo("claude-opus-5", 5.0, 25.0, 0.50, date(2026, 5, 31), True, "default_on", True),
        ModelInfo("claude-opus-4-8", 5.0, 25.0, 0.50, date(2026, 1, 31), True, "adaptive", False),
        ModelInfo("claude-sonnet-5", 2.0, 10.0, 0.20, date(2026, 1, 31), True, "always", False),
        ModelInfo("claude-opus-4-6", 5.0, 25.0, 0.50, date(2025, 8, 31), True, "adaptive", False),
        ModelInfo("claude-haiku-4-5", 1.0, 5.0, 0.10, date(2025, 7, 31), False, "manual", False),
        # Zhipu GLM-5.4 (open.bigmodel.cn, Anthropic-compatible endpoint; checked 2026-12-10):
        # 8 / 28 / 2 CNY per million input / output / cached tokens, no length tiers, no
        # charge for cache writes. It always thinks (disabling thinking is an error), its
        # default effort is max and it writes up to 128K tokens. Its training cutoff is not
        # published: the release date stands in, so every replay before it counts as
        # contaminated.
        ModelInfo("glm-5.4", 8 / CNY_PER_USD, 28 / CNY_PER_USD, 2 / CNY_PER_USD, date(2026, 11, 23), True,
                  "always", False, cache_write_multiplier=1.0, batch_discount=1.0, provider="zhipu",
                  structured_output=False, default_effort="max", max_output_tokens=128_000),
    )
}


def model_info(model_id: str) -> ModelInfo:
    try:
        return MODELS[model_id]
    except KeyError:
        raise KeyError(f"unknown model {model_id!r}; add it to qt861/ai/models.py with its prices") from None


_warned: set[str] = set()


def billing_info(model_id: str | None) -> ModelInfo:
    """Prices for a model that answered a call: never raises.

    The API may serve a request with a model this table does not list (a server-side
    fallback target added after this file was written). The call was billed all the same,
    so it is counted at the highest listed rates, which keeps the spending caps on the
    safe side, and a warning asks for the table to be updated.
    """
    info = MODELS.get(model_id or "") or MODELS.get((model_id or "").lower())
    if info is not None:
        return info
    if model_id not in _warned:
        _warned.add(model_id)
        logger.warning("model %r is not in qt861/ai/models.py: its calls are counted at the highest "
                       "listed prices until it is added", model_id)
    dearest = max(MODELS.values(), key=lambda m: (m.output_usd, m.input_usd))
    return ModelInfo(model_id or "unknown", dearest.input_usd, dearest.output_usd,
                     max(m.cache_read_usd for m in MODELS.values()), dearest.training_cutoff,
                     effort=False, thinking="always", fallbacks=False)


def clean_after(*model_ids: str) -> date:
    """First day on which every listed model is free of memorised hindsight."""
    return max(model_info(m).training_cutoff for m in model_ids)
