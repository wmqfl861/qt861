"""Step 1 of the AI reading: one structured record per archived item version.

The record depends only on the item's own text, never on the pipeline's state, so the
same (item version, model, prompt version) is extracted once and reused by the live
pipeline and by every replay that uses the same model. Which records a decision may use
is decided later, by the time the item became visible (``NewsStore.items_as_of``).

Items from general sources (the Fed, the SEC, Truth Social, GDELT) are only sent to the
model when they match an instrument's keywords; crypto sources always go.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from ..clock import opt_iso, to_iso, utc_now
from ..store.news_db import ItemVersion, NewsStore, SourceRecord
from ..store.research_db import ResearchStore
from .llm import LLMClient, LLMError, LLMRefusal, LLMRequest, clamp
from .prompts import load_prompt
from .schemas import CLAIM_TYPES, EVENT_TYPES, IMPACT_HORIZONS, extract_schema

logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 4000
CATEGORY_NAMES = {
    "media": "news media", "official": "official source", "person": "individual (blog, newsletter)",
    "index": "news index (GDELT)", "social": "social media (X)", "flash": "flash news wire",
}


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

    def describe(self) -> str:
        text = (f"{self.candidates} candidate(s): {self.extracted} extracted ({self.relevant} relevant), "
                f"{self.already_done} already done, {self.skipped_by_keywords} skipped by keywords, "
                f"{self.failed} failed, {self.refused} declined; cost {self.cost_usd:.4f} USD")
        if self.batch_id:
            text += f"; batch {self.batch_id}"
        return text


def available_at(item: ItemVersion, backfill_delay: timedelta) -> datetime | None:
    """When the item became visible, the same rule as ``NewsStore.items_as_of``."""
    if item.ingest_mode == "backfill":
        return item.published_at + backfill_delay if item.published_at else None
    return item.first_seen_at


def keyword_route(item: ItemVersion, instruments: Sequence) -> list[str]:
    """Instruments this item may concern, before any model reads it."""
    text = f"{item.title}\n{item.text[:MAX_TEXT_CHARS]}".lower()
    found = []
    for instrument in instruments:
        always = {s.lower() for s in instrument.news.get("sources_always_relevant") or ()}
        if item.source_id.lower() in always or any(word in text for word in instrument.keywords):
            found.append(instrument.code)
    return found


def build_request(item: ItemVersion, source: SourceRecord | None, instruments: Sequence, *, model: str,
                  effort: str | None, thinking_off: bool) -> LLMRequest:
    prompt = load_prompt("extract")
    names = ", ".join(f"{i.code} ({i.name})" for i in instruments)
    source_line = source.name if source else item.source_id
    category = CATEGORY_NAMES.get(source.category, source.category) if source else "unknown"
    text = item.text[:MAX_TEXT_CHARS] + ("\n[truncated]" if len(item.text) > MAX_TEXT_CHARS else "")
    lines = [
        f"Instruments: {names}",
        f"Source: {source_line} ({category})",
        f"Published: {opt_iso(item.published_at) or 'unknown'}",
    ]
    if item.author:
        lines.append(f"Author: {item.author}")
    if item.url:
        lines.append(f"URL: {item.url}")
    lines += ["", f"Title: {item.title}", "", "Text:", text or "(no text beyond the title)"]
    return LLMRequest(
        purpose="extract", model=model, prompt_version=prompt.version, system=prompt.text,
        user="\n".join(lines), schema=extract_schema([i.code for i in instruments]),
        effort=effort, max_tokens=2048 if thinking_off else 8192, thinking_off=thinking_off,
        custom_id=f"iv{item.item_version_id}",
    )


def to_row(item: ItemVersion, data: dict, *, model: str, prompt_version: str, created_at: datetime,
           backfill_delay: timedelta, codes: Sequence[str]) -> dict:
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
        "credibility": clamp(data.get("credibility"), 0, 1, 0.5),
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


class Extractor:
    def __init__(self, news: NewsStore, research: ResearchStore, llm: LLMClient, instruments: Sequence, *,
                 model: str, effort: str | None = "low", thinking_off: bool = True,
                 backfill_delay: timedelta = timedelta(minutes=15), workers: int = 4,
                 exclude_sources: Sequence[str] = (), now: Callable[[], datetime] = utc_now) -> None:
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
        self._now = now
        self.prompt_version = load_prompt("extract").version
        self.sources = news.source_records()

    @property
    def cursor_name(self) -> str:
        return f"extract:{self.model}:{self.prompt_version}"

    def select(self, items: Sequence[ItemVersion], stats: ExtractStats) -> list[tuple[ItemVersion, list]]:
        done = self.research.extracted_ids([i.item_version_id for i in items], self.model, self.prompt_version)
        todo = []
        for item in items:
            stats.candidates += 1
            if item.item_version_id in done:
                stats.already_done += 1
                continue
            if item.source_id in self.exclude:
                stats.skipped_by_keywords += 1
                continue
            codes = keyword_route(item, self.instruments)
            if not codes:
                stats.skipped_by_keywords += 1
                continue
            todo.append((item, [i for i in self.instruments if i.code in codes]))
        return todo

    def _request(self, item: ItemVersion, instruments: list) -> LLMRequest:
        return build_request(item, self.sources.get(item.source_id), instruments, model=self.model,
                             effort=self.effort, thinking_off=self.thinking_off)

    def _store(self, item: ItemVersion, data: dict, stats: ExtractStats) -> None:
        row = to_row(item, data, model=self.model, prompt_version=self.prompt_version, created_at=self._now(),
                     backfill_delay=self.backfill_delay, codes=[i.code for i in self.instruments])
        self.research.save_extraction(row)
        stats.extracted += 1
        stats.relevant += row["relevant"]

    def _store_refusal(self, item: ItemVersion, stats: ExtractStats) -> None:
        self.research.save_extraction(refusal_row(item, model=self.model, prompt_version=self.prompt_version,
                                                  created_at=self._now(), backfill_delay=self.backfill_delay))
        stats.refused += 1

    # ------------------------------------------------------------------- live

    def run_pending(self, max_items: int = 2000) -> ExtractStats:
        """Extract every archived version not read yet by this model and prompt, in order."""
        stats = ExtractStats()
        cursor = int(self.research.get_cursor(self.cursor_name, "0") or 0)
        items = self.news.versions_after(cursor, limit=max_items)
        if not items:
            return stats
        todo = self.select(items, stats)
        failed_ids: list[int] = []

        def work(pair):
            item, instruments = pair
            try:
                return item, self.llm.call(self._request(item, instruments)), None
            except LLMRefusal as exc:
                return item, None, exc
            except LLMError as exc:
                return item, None, exc

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for item, result, error in pool.map(work, todo):
                if isinstance(error, LLMRefusal):
                    self._store_refusal(item, stats)
                elif error is not None:
                    stats.failed += 1
                    stats.errors.append(str(error)[:300])
                    failed_ids.append(item.item_version_id)
                else:
                    stats.cost_usd += result.cost_usd
                    self._store(item, result.data, stats)
        # Advance past everything handled; stop before the first failure so it is retried.
        last = items[-1].item_version_id
        if failed_ids:
            last = min(failed_ids) - 1
        if last > cursor:
            self.research.set_cursor(self.cursor_name, str(last), self._now())
        return stats

    # ---------------------------------------------------------------- history

    def items_in_window(self, start: datetime, end: datetime) -> list[ItemVersion]:
        return self.news.items_as_of(end, since=start, backfill_delay=self.backfill_delay)

    def run_window(self, start: datetime, end: datetime, *, batch: bool = True,
                   poll_seconds: float = 60, max_wait_hours: float = 26,
                   sleep: Callable[[float], None] = time.sleep) -> ExtractStats:
        """Extract the items that became visible in ``(start, end]`` (history and replays).

        With ``batch`` the requests go through the Batches API at half price; the call
        waits for the batch. The batch id is saved, so an interrupted run resumes it.
        """
        stats = ExtractStats()
        todo = self.select(self.items_in_window(start, end), stats)
        if not todo:
            return stats
        if not batch:
            for item, instruments in todo:
                try:
                    result = self.llm.call(self._request(item, instruments))
                except LLMRefusal:
                    self._store_refusal(item, stats)
                    continue
                except LLMError as exc:
                    stats.failed += 1
                    stats.errors.append(str(exc)[:300])
                    continue
                stats.cost_usd += result.cost_usd
                self._store(item, result.data, stats)
            return stats
        requests = {f"iv{item.item_version_id}": self._request(item, instruments) for item, instruments in todo}
        by_id = {f"iv{item.item_version_id}": item for item, _ in todo}
        for start_index in range(0, len(requests), 10_000):
            chunk = dict(list(requests.items())[start_index:start_index + 10_000])
            pending_name = f"batch:{self.cursor_name}:{to_iso(start)}:{to_iso(end)}:{start_index}"
            batch_id = self.research.get_cursor(pending_name)
            if not batch_id:
                batch_id = self.llm.submit_batch(list(chunk.values()))
                self.research.set_cursor(pending_name, batch_id, self._now())
            stats.batch_id = batch_id
            waited = 0.0
            while self.llm.batch_status(batch_id) != "ended":
                if waited > max_wait_hours * 3600:
                    raise LLMError(f"batch {batch_id} still running after {max_wait_hours} h")
                sleep(poll_seconds)
                waited += poll_seconds
            for custom_id, outcome in self.llm.collect_batch(batch_id, chunk).items():
                item = by_id[custom_id]
                if isinstance(outcome, LLMRefusal):
                    self._store_refusal(item, stats)
                elif isinstance(outcome, Exception):
                    stats.failed += 1
                    stats.errors.append(str(outcome)[:300])
                else:
                    stats.cost_usd += outcome.cost_usd
                    self._store(item, outcome.data, stats)
            # Collected: a later run over the same window sends what failed in a new batch.
            self.research.set_cursor(pending_name, "", self._now())
        return stats
