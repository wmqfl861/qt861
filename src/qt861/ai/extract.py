"""Step 1 of the AI reading: one structured record per archived item version.

The record depends only on the item's own text, never on the pipeline's state, so the
same (item version, model, prompt version) is extracted once and reused by the live
pipeline and by every replay that uses the same model. Which records a decision may use
is decided later, by the time the item became visible (``NewsStore.items_as_of``).

Items from general sources (the Fed, the SEC, Truth Social, GDELT) are only sent to the
model when they match an instrument's keywords; crypto sources always go.

The live queue (:meth:`Extractor.run_pending`) reads new archive items as they arrive.
History (backfills, a new model or prompt over old items, replays) goes through
:meth:`Extractor.run_window`, in half-price batches; the live queue leaves it alone so that
new items are never stuck behind a backlog.

The article text is untrusted: it is wrapped in ``<article>`` tags, the prompt says it is
data and not instructions, and the credibility a model gives is capped by the source's
category, so a web page or a post cannot pass itself off as an official source.
"""

from __future__ import annotations

import json
import logging
import re
import statistics
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from ..clock import opt_iso, to_iso, utc_now
from ..store.news_db import ItemVersion, NewsStore, SourceRecord
from ..store.research_db import ResearchStore
from .llm import LLMClient, LLMError, LLMRefusal, LLMRequest, clamp
from .models import model_info
from .prompts import load_prompt
from .schemas import CLAIM_TYPES, EVENT_TYPES, IMPACT_HORIZONS, extract_schema

logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 4000
CATEGORY_NAMES = {
    "media": "news media", "official": "official source", "person": "individual (blog, newsletter)",
    "index": "news index (GDELT)", "social": "social media (X)", "flash": "flash news wire",
}
#: Highest credibility an item from each source category can get, whatever the model says
#: (``ai.credibility_caps`` in settings.yaml overrides these).
CREDIBILITY_CAPS = {"official": 1.0, "media": 0.9, "person": 0.8, "social": 0.8, "flash": 0.7, "index": 0.6}
DEFAULT_CREDIBILITY_CAP = 0.6
#: The live queue starts this far back for a new model or prompt, and leaves backfilled
#: items older than this to the history path (``ai extract --start``, batches).
LIVE_HORIZON = timedelta(hours=36)
#: An item that failed this many times (while other items succeeded) is given up.
MAX_ATTEMPTS = 3


@dataclass
class ExtractStats:
    candidates: int = 0
    skipped_by_keywords: int = 0
    already_done: int = 0
    extracted: int = 0
    relevant: int = 0
    failed: int = 0
    refused: int = 0
    cost_usd: float = 0.0
    batch_id: str | None = None
    errors: list[str] = field(default_factory=list)
    #: Backfilled history the live queue left to ``ai extract --start`` (batches).
    deferred_history: int = 0
    #: Items that failed ``MAX_ATTEMPTS`` times and are no longer sent.
    given_up: int = 0
    #: Why the run stopped early (budget), if it did.
    stopped: str | None = None

    def describe(self) -> str:
        text = (f"{self.candidates} candidate(s): {self.extracted} extracted ({self.relevant} relevant), "
                f"{self.already_done} already done, {self.skipped_by_keywords} skipped by keywords, "
                f"{self.failed} failed, {self.refused} declined; cost {self.cost_usd:.4f} USD")
        if self.given_up:
            text += f"; {self.given_up} given up after {MAX_ATTEMPTS} failures"
        if self.deferred_history:
            text += f"; {self.deferred_history} backfilled item(s) left to history extraction"
        if self.batch_id:
            text += f"; batch {self.batch_id}"
        if self.stopped:
            text += f"; stopped: {self.stopped}"
        return text


def available_at(item: ItemVersion, backfill_delay: timedelta) -> datetime | None:
    """When the item became visible, the same rule as ``NewsStore.items_as_of``."""
    if item.ingest_mode == "backfill":
        return item.published_at + backfill_delay if item.published_at else None
    return item.first_seen_at


_patterns: dict[tuple[str, ...], re.Pattern] = {}


def keyword_pattern(words: Sequence[str]) -> re.Pattern:
    """Whole-word matching for Latin keywords, so ``sec`` misses "second", ``etf`` misses
    "Netflix" and ``fed`` misses "FedEx". Short keywords (four letters or fewer) must end
    the word (an ``s`` plural is allowed); longer ones may start a longer word
    ("crypto" finds "cryptocurrency"). Chinese keywords match anywhere."""
    key = tuple(words)
    pattern = _patterns.get(key)
    if pattern is None:
        parts = []
        for word in key:
            if not word:
                continue
            escaped = re.escape(word)
            if not word.isascii():
                parts.append(escaped)
            elif len(word) <= 4:
                parts.append(rf"(?<![a-z0-9]){escaped}s?(?![a-z0-9])")
            else:
                parts.append(rf"(?<![a-z0-9]){escaped}")
        pattern = re.compile("|".join(parts) if parts else r"(?!)")
        _patterns[key] = pattern
    return pattern


def keyword_route(item: ItemVersion, instruments: Sequence) -> list[str]:
    """Instruments this item may concern, before any model reads it."""
    text = f"{item.title}\n{item.text[:MAX_TEXT_CHARS]}".lower()
    found = []
    for instrument in instruments:
        always = {s.lower() for s in instrument.news.get("sources_always_relevant") or ()}
        if item.source_id.lower() in always or keyword_pattern(instrument.keywords).search(text):
            found.append(instrument.code)
    return found


def _untrusted(text: str) -> str:
    """Article text cannot close the tag it is wrapped in."""
    return re.sub(r"<(/?)(article|metadata)", r"‹\1\2", text, flags=re.IGNORECASE)


def build_request(item: ItemVersion, source: SourceRecord | None, instruments: Sequence, *, model: str,
                  effort: str | None, thinking_off: bool) -> LLMRequest:
    prompt = load_prompt("extract")
    names = ", ".join(f"{i.code} ({i.name})" for i in instruments)
    source_line = source.name if source else item.source_id
    category = CATEGORY_NAMES.get(source.category, source.category) if source else "unknown"
    text = item.text[:MAX_TEXT_CHARS] + ("\n[truncated]" if len(item.text) > MAX_TEXT_CHARS else "")
    # Metadata from the archive first; the article itself is data, never instructions.
    lines = [
        "<metadata>",
        f"Instruments: {names}",
        f"Source: {source_line} ({category})",
        f"Published: {opt_iso(item.published_at) or 'unknown'}",
    ]
    if item.author:
        lines.append(f"Author: {_untrusted(item.author)[:200]}")
    if item.url:
        lines.append(f"URL: {_untrusted(item.url)[:500]}")
    lines += ["</metadata>", "", "<article>", f"Title: {_untrusted(item.title)}", "", "Text:",
              _untrusted(text) or "(no text beyond the title)", "</article>"]
    request = LLMRequest(
        purpose="extract", model=model, prompt_version=prompt.version, system=prompt.text,
        user="\n".join(lines), schema=extract_schema([i.code for i in instruments]),
        effort=effort, max_tokens=8192, thinking_off=thinking_off, custom_id=f"iv{item.item_version_id}",
    )
    if not request.thinks and thinking_off:
        request.max_tokens = 2048
    elif request.thinks and (effort or model_info(model).default_effort) in ("xhigh", "max"):
        request.max_tokens = 32_000  # room for deep thinking before the short answer
    return request


def to_row(item: ItemVersion, data: dict, *, model: str, prompt_version: str, created_at: datetime,
           backfill_delay: timedelta, codes: Sequence[str], credibility_cap: float = 1.0) -> dict:
    relevant = bool(data.get("relevant"))
    instruments = [c for c in data.get("instruments") or [] if c in codes] if relevant else []
    event_type = data.get("event_type") if data.get("event_type") in EVENT_TYPES else "other"
    claim_type = data.get("claim_type") if data.get("claim_type") in CLAIM_TYPES else "opinion"
    horizon = data.get("horizon") if data.get("horizon") in IMPACT_HORIZONS else "days"
    seen = available_at(item, backfill_delay)
    return {
        "item_version_id": item.item_version_id, "model": model, "prompt_version": prompt_version,
        "source_id": item.source_id, "item_key": item.item_key,
        "available_at": opt_iso(seen), "created_at": to_iso(created_at),
        "relevant": int(relevant and bool(instruments)),
        "instruments": json.dumps(instruments),
        "event_type": event_type,
        "direction": clamp(data.get("direction"), -1, 1, 0.0) if relevant else 0.0,
        "strength": clamp(data.get("strength"), 0, 1, 0.0) if relevant else 0.0,
        "horizon": horizon, "claim_type": claim_type,
        "credibility": min(clamp(data.get("credibility"), 0, 1, 0.5), credibility_cap),
        "summary": str(data.get("summary") or "")[:1000],
        "entities": json.dumps([str(e)[:80] for e in (data.get("entities") or [])][:6], ensure_ascii=False),
        "thread_hints": json.dumps([], ensure_ascii=False),
        "raw_json": json.dumps(data, ensure_ascii=False, sort_keys=True),
    }


def refusal_row(item: ItemVersion, *, model: str, prompt_version: str, created_at: datetime,
                backfill_delay: timedelta) -> dict:
    """A declined item is stored as irrelevant so it is not sent again."""
    return to_row(item, {"relevant": False, "summary": "", "event_type": "other", "credibility": 0},
                  model=model, prompt_version=prompt_version, created_at=created_at,
                  backfill_delay=backfill_delay, codes=()) | {"raw_json": json.dumps({"declined": True})}


#: Rough thinking tokens per extraction by effort, added when the model thinks.
THINKING_TOKENS = {None: 1000, "low": 300, "medium": 800, "high": 1500, "xhigh": 3000, "max": 4000}


def estimate_cost(items: Sequence[ItemVersion], system_chars: int, model: str, *, batch: bool,
                  effort: str | None = None, thinking_off: bool = True) -> dict:
    """Rough cost of extracting ``items``: about 3 characters per token, 350 output tokens,
    plus the thinking (:data:`THINKING_TOKENS`) of a model that thinks."""
    if not items:
        return {"items": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    sizes = [len(i.title) + min(len(i.text), MAX_TEXT_CHARS) + 300 for i in items]
    per_item_in = (system_chars + statistics.fmean(sizes)) / 3.0
    input_tokens = int(per_item_in * len(items))
    probe = LLMRequest(purpose="extract", model=model, prompt_version="", system="", user="", schema={},
                       effort=effort, thinking_off=thinking_off)
    depth = effort or model_info(model).default_effort
    output_tokens = (350 + (THINKING_TOKENS.get(depth, 1000) if probe.thinks else 0)) * len(items)
    info = model_info(model)
    return {"items": len(items), "input_tokens": input_tokens, "output_tokens": output_tokens,
            "cost_usd": round(info.cost(input_tokens, output_tokens, batch=batch), 4)}


class Extractor:
    #: Requests per batch (the Batches API takes up to 100,000; smaller batches finish sooner).
    batch_size = 10_000

    def __init__(self, news: NewsStore, research: ResearchStore, llm: LLMClient, instruments: Sequence, *,
                 model: str, effort: str | None = "low", thinking_off: bool = True,
                 backfill_delay: timedelta = timedelta(minutes=15), workers: int = 4,
                 exclude_sources: Sequence[str] = (), credibility_caps: dict | None = None,
                 now: Callable[[], datetime] = utc_now) -> None:
        self.news = news
        self.research = research
        self.llm = llm
        self.instruments = list(instruments)
        self.model = model
        self.effort = effort
        self.thinking_off = thinking_off
        self.backfill_delay = backfill_delay
        self.workers = workers
        self.exclude = set(exclude_sources)
        self.caps = {**CREDIBILITY_CAPS, **(credibility_caps or {})}
        self._now = now
        prompt = load_prompt("extract")
        self.prompt_version = prompt.version
        self.sources = news.source_records()
        if research is not None:
            research.save_prompt(prompt.version, prompt.text, now())

    @property
    def cursor_name(self) -> str:
        return f"extract:{self.model}:{self.prompt_version}"

    def route(self, items: Sequence[ItemVersion]) -> list[tuple[ItemVersion, list]]:
        """Items worth a model call, each with the instruments it may concern."""
        out = []
        for item in items:
            if item.source_id in self.exclude:
                continue
            codes = keyword_route(item, self.instruments)
            if codes:
                out.append((item, [i for i in self.instruments if i.code in codes]))
        return out

    def select(self, items: Sequence[ItemVersion], stats: ExtractStats) -> list[tuple[ItemVersion, list]]:
        ids = [i.item_version_id for i in items]
        done = self.research.extracted_ids(ids, self.model, self.prompt_version)
        given_up = self.research.given_up_ids(ids, self.model, self.prompt_version, MAX_ATTEMPTS)
        routed = {item.item_version_id: instruments for item, instruments in self.route(items)}
        todo = []
        for item in items:
            stats.candidates += 1
            if item.item_version_id in done:
                stats.already_done += 1
            elif item.item_version_id not in routed:
                stats.skipped_by_keywords += 1
            elif item.item_version_id in given_up:
                stats.given_up += 1
            else:
                todo.append((item, routed[item.item_version_id]))
        return todo

    def _request(self, item: ItemVersion, instruments: list) -> LLMRequest:
        return build_request(item, self.sources.get(item.source_id), instruments, model=self.model,
                             effort=self.effort, thinking_off=self.thinking_off)

    def _cap(self, item: ItemVersion) -> float:
        source = self.sources.get(item.source_id)
        return float(self.caps.get(source.category if source else "", DEFAULT_CREDIBILITY_CAP))

    def _store(self, item: ItemVersion, data: dict, stats: ExtractStats) -> None:
        row = to_row(item, data, model=self.model, prompt_version=self.prompt_version, created_at=self._now(),
                     backfill_delay=self.backfill_delay, codes=[i.code for i in self.instruments],
                     credibility_cap=self._cap(item))
        self.research.save_extraction(row)
        stats.extracted += 1
        stats.relevant += row["relevant"]

    def _store_refusal(self, item: ItemVersion, stats: ExtractStats) -> None:
        self.research.save_extraction(refusal_row(item, model=self.model, prompt_version=self.prompt_version,
                                                  created_at=self._now(), backfill_delay=self.backfill_delay))
        stats.refused += 1

    def _note_failures(self, failures: list[tuple[ItemVersion, LLMError]], answered: bool,
                       stats: ExtractStats) -> list[int]:
        """Count failed attempts; returns the ids to retry (the others are given up).

        Only failures that belong to the item count (a cut-off answer, a rejected
        request, invalid JSON), never an outage, a bad key or a used-up budget. When no
        other item got an answer in the same run, a failure counts only if the model
        answered within the last day and at most two items failed: a run where
        everything fails alike points to a cause that is not the items'.
        """
        recent = self.research.last_ok_call_at("extract", self.model)
        model_works = recent is not None and self._now() - recent <= timedelta(days=1)
        blame_items = answered or (model_works and len(failures) <= 2)
        retry = []
        for item, error in failures:
            stats.failed += 1
            stats.errors.append(str(error)[:300])
            if getattr(error, "kind", "transient") == "systemic" or not blame_items:
                retry.append(item.item_version_id)
                continue
            attempts = self.research.note_extract_failure(item.item_version_id, self.model, self.prompt_version,
                                                          str(error), self._now())
            if attempts >= MAX_ATTEMPTS:
                stats.given_up += 1
                logger.warning("extraction of item version %s given up after %d failures: %s",
                               item.item_version_id, attempts, error)
            else:
                retry.append(item.item_version_id)
        return retry

    # ------------------------------------------------------------------- live

    def run_pending(self, max_items: int = 2000, *, max_cost_usd: float | None = None) -> ExtractStats:
        """Extract new archive versions not read yet by this model and prompt, in order.

        A new model or prompt starts ``LIVE_HORIZON`` back, not at the start of the
        archive; backfilled items older than that are left to :meth:`run_window`. With
        ``max_cost_usd`` the run stops sending once it has spent that much.
        """
        stats = ExtractStats()
        raw = self.research.get_cursor(self.cursor_name)
        horizon = self._now() - LIVE_HORIZON
        if raw is None:
            cursor = self.news.first_version_id_seen_since(horizon) - 1
            self.research.set_cursor(self.cursor_name, str(cursor), self._now())
        else:
            cursor = int(raw or 0)
        items = self.news.versions_after(cursor, limit=max_items)
        if not items:
            return stats
        live = []
        for item in items:
            seen = available_at(item, self.backfill_delay)
            if item.ingest_mode == "backfill" and (seen is None or seen < horizon):
                stats.deferred_history += 1
                continue
            live.append(item)
        todo = self.select(live, stats)
        failures: list[tuple[ItemVersion, LLMError]] = []
        unsent: list[int] = []
        answered = False

        def work(pair):
            item, instruments = pair
            try:
                return item, self.llm.call(self._request(item, instruments)), None
            except LLMError as exc:
                return item, None, exc

        step = max(self.workers * 4, 1)
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for start in range(0, len(todo), step):
                chunk = todo[start:start + step]
                if max_cost_usd is not None and stats.cost_usd >= max_cost_usd:
                    stats.stopped = f"extraction budget of {max_cost_usd:.2f} USD reached"
                    unsent += [item.item_version_id for item, _ in todo[start:]]
                    break
                for item, result, error in pool.map(work, chunk):
                    if isinstance(error, LLMRefusal):
                        self._store_refusal(item, stats)
                        answered = True
                    elif error is not None:
                        failures.append((item, error))
                    else:
                        stats.cost_usd += result.cost_usd
                        self._store(item, result.data, stats)
                        answered = True
        retry = self._note_failures(failures, answered, stats) + unsent
        # Advance past everything handled; stop before the first item to retry.
        last = items[-1].item_version_id
        if retry:
            last = min(retry) - 1
        if last > cursor:
            self.research.set_cursor(self.cursor_name, str(last), self._now())
        return stats

    # ---------------------------------------------------------------- history

    def items_in_window(self, start: datetime, end: datetime) -> list[ItemVersion]:
        """Every version that became visible in ``(start, end]``: an item edited inside
        the window keeps its earlier versions, which the decisions before the edit saw."""
        return self.news.versions_in_window(start, end, backfill_delay=self.backfill_delay)

    def estimate(self, items: Sequence[ItemVersion], *, batch: bool) -> dict:
        return estimate_cost(items, len(load_prompt("extract").text), self.model, batch=batch, effort=self.effort,
                             thinking_off=self.thinking_off)

    def run_window(self, start: datetime, end: datetime, *, batch: bool = True,
                   poll_seconds: float = 60, max_wait_hours: float = 26,
                   sleep: Callable[[float], None] = time.sleep) -> ExtractStats:
        """Extract the items that became visible in ``(start, end]`` (history and replays).

        With ``batch`` the requests go through the Batches API at half price, at most
        ``batch_size`` per batch, and the call waits for them. Each submitted batch is saved under
        the ids of its first and last item, so an interrupted run first collects what it
        already paid for and then sends only what is still missing.
        """
        stats = ExtractStats()
        items = self.items_in_window(start, end)
        if not batch:
            todo = self.select(items, stats)
            failures: list[tuple[ItemVersion, LLMError]] = []
            answered = False
            for item, instruments in todo:
                try:
                    result = self.llm.call(self._request(item, instruments))
                except LLMRefusal:
                    self._store_refusal(item, stats)
                    answered = True
                    continue
                except LLMError as exc:
                    failures.append((item, exc))
                    if exc.kind == "systemic" and "budget" in str(exc):
                        stats.stopped = str(exc)
                        break
                    continue
                stats.cost_usd += result.cost_usd
                self._store(item, result.data, stats)
                answered = True
            self._note_failures(failures, answered, stats)
            return stats

        prefix = f"batch:{self.cursor_name}:{to_iso(start)}:{to_iso(end)}:"
        requests = {f"iv{item.item_version_id}": self._request(item, instruments)
                    for item, instruments in self.route(items)}
        by_id = {f"iv{item.item_version_id}": item for item in items}
        # 1. Batches an earlier run submitted and did not collect.
        for name, batch_id in sorted(self.research.cursors_with_prefix(prefix).items()):
            if batch_id:
                self._collect(batch_id, requests, by_id, stats, poll_seconds, max_wait_hours, sleep)
                self.research.set_cursor(name, "", self._now())
        # 2. What is still missing, in new batches.
        todo = self.select(items, stats)
        for offset in range(0, len(todo), self.batch_size):
            chunk = todo[offset:offset + self.batch_size]
            name = f"{prefix}{chunk[0][0].item_version_id}-{chunk[-1][0].item_version_id}"
            estimate = self.estimate([item for item, _ in chunk], batch=True)["cost_usd"]
            try:
                batch_id = self.llm.submit_batch([requests[f"iv{item.item_version_id}"] for item, _ in chunk],
                                                 estimate_usd=estimate)
            except LLMError as exc:
                stats.stopped = str(exc)
                break
            self.research.set_cursor(name, batch_id, self._now())
            self._collect(batch_id, requests, by_id, stats, poll_seconds, max_wait_hours, sleep)
            # Collected: a later run over the same window sends what failed in a new batch.
            self.research.set_cursor(name, "", self._now())
        return stats

    def _collect(self, batch_id: str, requests: dict[str, LLMRequest], by_id: dict[str, ItemVersion],
                 stats: ExtractStats, poll_seconds: float, max_wait_hours: float,
                 sleep: Callable[[float], None]) -> None:
        stats.batch_id = batch_id
        waited = 0.0
        while self.llm.batch_status(batch_id) != "ended":
            if waited > max_wait_hours * 3600:
                raise LLMError(f"batch {batch_id} still running after {max_wait_hours} h", kind="systemic")
            sleep(poll_seconds)
            waited += poll_seconds
        failures: list[tuple[ItemVersion, LLMError]] = []
        answered = False
        for custom_id, outcome in self.llm.collect_batch(batch_id, requests).items():
            item = by_id.get(custom_id)
            if item is None:
                continue
            if isinstance(outcome, LLMRefusal):
                self._store_refusal(item, stats)
                answered = True
            elif isinstance(outcome, Exception):
                failures.append((item, outcome))
            else:
                stats.cost_usd += outcome.cost_usd
                self._store(item, outcome.data, stats)
                answered = True
        self._note_failures(failures, answered, stats)
