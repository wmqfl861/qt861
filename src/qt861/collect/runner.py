"""Scheduling loop: fetch every source on its interval and archive what is new.

One source failing never stops the others, every attempt is written to ``fetch_log``,
and a possible loss of items is flagged there as ``overflow`` so that the "seven clean
days" gate of the plan can be checked from data rather than from memory.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from ..clock import utc_now
from ..config import CollectConfig, SourceConfig
from ..store.news_db import IngestStats, NewsStore, SourceRecord
from .base import Collector, FetchError
from .blockbeats import BlockBeatsCollector
from .gdelt import GdeltCollector
from .http import HttpClient
from .rss import RssCollector
from .x_api import XCollector

logger = logging.getLogger("qt861.collect")

MAX_BACKOFF_SECONDS = 3600


def missing_key(source: SourceConfig) -> str | None:
    """The environment variable this source needs and this machine lacks, if any."""
    if source.kind == "x":
        token_env = str(source.options.get("token_env", "X_BEARER_TOKEN"))
        return None if os.environ.get(token_env) else token_env
    return None


def make_collector(source: SourceConfig, http: HttpClient, config: CollectConfig) -> Collector | None:
    """Build the collector for one source, or None when it cannot run here (no key)."""
    if source.kind == "rss":
        return RssCollector(source, http)
    if source.kind == "gdelt":
        return GdeltCollector(source, http)
    if source.kind == "blockbeats":
        return BlockBeatsCollector(source, http)
    if source.kind == "x":
        missing = missing_key(source)
        if missing:
            logger.info("%s: skipped, %s is not set", source.id, missing)
            return None
        return XCollector.from_config(source, http, config)
    raise ValueError(f"{source.id}: no collector for kind {source.kind!r}")


def build_collectors(
    config: CollectConfig,
    http: HttpClient | None = None,
    *,
    only: Sequence[str] | None = None,
) -> list[Collector]:
    """One collector per enabled source (or per id in ``only``, enabled or not)."""
    http = http or HttpClient(config.http)
    wanted = set(only) if only else None
    if wanted:
        unknown = wanted - {source.id for source in config.sources}
        if unknown:
            raise ValueError(f"unknown source id(s): {', '.join(sorted(unknown))}")
    collectors: list[Collector] = []
    for source in config.sources:
        if wanted is not None:
            if source.id not in wanted:
                continue
        elif not source.enabled:
            continue
        collector = make_collector(source, http, config)
        if collector is not None:
            collectors.append(collector)
    return collectors


@dataclass(frozen=True)
class SourceOutcome:
    source_id: str
    ok: bool
    stats: IngestStats = field(default_factory=IngestStats)
    http_status: int | None = None
    not_modified: bool = False
    bootstrap: bool = False
    overflow: bool = False
    error: str | None = None


class Runner:
    def __init__(
        self,
        store: NewsStore,
        collectors: Sequence[Collector],
        *,
        now_fn: Callable[[], datetime] = utc_now,
        sleep_fn: Callable[[float], None] = time.sleep,
        pause_seconds: float = 1.0,
    ) -> None:
        self.store = store
        self.collectors = list(collectors)
        self.now_fn = now_fn
        self.sleep_fn = sleep_fn
        self.pause_seconds = pause_seconds
        self._last_attempt: dict[str, datetime] = {}
        self._failures: dict[str, int] = {}
        now = now_fn()
        for collector in self.collectors:
            source = collector.source
            store.register_source(
                SourceRecord(
                    source.id, source.kind, source.name, source.category, source.url, source.lang
                ),
                now,
            )
            # Resume the schedule after a restart instead of fetching everything at once.
            last = store.last_attempt_at(source.id)
            if last is not None:
                self._last_attempt[source.id] = last
            self._failures[source.id] = store.consecutive_failures(source.id)

    # ------------------------------------------------------------- scheduling

    def next_due(self, source: SourceConfig) -> datetime | None:
        """When the source is due next; None means it has never been attempted."""
        last = self._last_attempt.get(source.id)
        if last is None:
            return None
        failures = min(self._failures.get(source.id, 0), 10)
        delay = source.interval_seconds * (2**failures)
        return last + timedelta(seconds=min(delay, max(MAX_BACKOFF_SECONDS, source.interval_seconds)))

    def is_due(self, source: SourceConfig, now: datetime) -> bool:
        due = self.next_due(source)
        return due is None or now >= due

    def run_once(self, *, force: bool = False) -> list[SourceOutcome]:
        """Fetch every source that is due (or every source with ``force``)."""
        outcomes: list[SourceOutcome] = []
        for collector in self.collectors:
            if not force and not self.is_due(collector.source, self.now_fn()):
                continue
            if outcomes and self.pause_seconds:
                self.sleep_fn(self.pause_seconds)
            outcomes.append(self._run_source(collector))
        return outcomes

    def run_forever(
        self, tick_seconds: float = 5.0, stop: Callable[[], bool] | None = None
    ) -> None:
        logger.info("collecting from %d source(s)", len(self.collectors))
        while True:
            try:
                self.run_once()
            except Exception:  # a storage error must not end collection for good
                logger.exception("collection cycle failed; retrying")
            if stop is not None and stop():
                return
            self.sleep_fn(tick_seconds)

    # ------------------------------------------------------------------ fetch

    def _run_source(self, collector: Collector) -> SourceOutcome:
        source = collector.source
        started = self.now_fn()
        self._last_attempt[source.id] = started
        bootstrap = not self.store.has_successful_fetch(source.id)
        last_ok_at = self.store.last_ok_at(source.id)
        try:
            result = collector.fetch(self.store.get_state(source.id))
            stats = IngestStats()
            overflow = False
            if not result.not_modified:
                stats = self.store.record_items(
                    source.id,
                    result.items,
                    seen_at=result.received_at,
                    ingest_mode="bootstrap" if bootstrap else "live",
                )
                overflow = not bootstrap and collector.possible_gap(result, stats, last_ok_at)
            self.store.set_state(source.id, result.state, result.received_at)
            outcome = SourceOutcome(
                source.id, True, stats, result.http_status, result.not_modified, bootstrap, overflow
            )
        except FetchError as exc:
            outcome = SourceOutcome(source.id, False, http_status=exc.http_status, error=str(exc))
        except Exception as exc:
            logger.exception("%s: unexpected error", source.id)
            outcome = SourceOutcome(source.id, False, error=f"{type(exc).__name__}: {exc}")

        self.store.log_fetch(
            source.id,
            started_at=started,
            finished_at=self.now_fn(),
            ok=outcome.ok,
            http_status=outcome.http_status,
            not_modified=outcome.not_modified,
            stats=outcome.stats,
            overflow=outcome.overflow,
            error=outcome.error,
        )
        self._failures[source.id] = 0 if outcome.ok else self._failures.get(source.id, 0) + 1
        _log_outcome(outcome)
        return outcome


def _log_outcome(outcome: SourceOutcome) -> None:
    if not outcome.ok:
        logger.warning("%s: failed: %s", outcome.source_id, outcome.error)
        return
    if outcome.not_modified:
        logger.debug("%s: not modified", outcome.source_id)
        return
    stats = outcome.stats
    message = "%s: %d seen, %d new, %d changed%s"
    suffix = " (first fetch)" if outcome.bootstrap else ""
    if outcome.overflow:
        logger.warning(
            message + ": POSSIBLE GAP, items may have been missed",
            outcome.source_id, stats.n_seen, stats.n_new, stats.n_changed, suffix,
        )
    elif stats.n_new or stats.n_changed or outcome.bootstrap:
        logger.info(message, outcome.source_id, stats.n_seen, stats.n_new, stats.n_changed, suffix)
    else:
        logger.debug(message, outcome.source_id, stats.n_seen, stats.n_new, stats.n_changed, suffix)
