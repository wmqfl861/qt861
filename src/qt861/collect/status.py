"""Coverage report: is every source alive, and has anything been missed?

The plan's gate for news collection is seven consecutive days without a missed item.
"Missed" is measured, not assumed: the runner flags a fetch as ``overflow`` when a
source's window rolled over between two fetches. A source is clean since its first good
fetch or its last overflow, whichever is later.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from ..config import SourceConfig
from ..store.news_db import FetchHealth, NewsStore

GATE_DAYS = 7


@dataclass(frozen=True)
class SourceStatus:
    source: SourceConfig
    health: FetchHealth
    verdict: str
    clean_since: datetime | None

    def clean_days(self, now: datetime) -> float:
        if self.clean_since is None:
            return 0.0
        return max(0.0, (now - self.clean_since).total_seconds() / 86400)


def build_status(
    store: NewsStore,
    sources: Sequence[SourceConfig],
    now: datetime,
    *,
    window: timedelta = timedelta(days=GATE_DAYS),
) -> list[SourceStatus]:
    statuses = []
    for source in sources:
        health = store.fetch_health(source.id, now - window)
        statuses.append(_judge(source, health, now, window))
    return statuses


def _judge(
    source: SourceConfig, health: FetchHealth, now: datetime, window: timedelta
) -> SourceStatus:
    if health.first_ok_at is None:
        return SourceStatus(source, health, "NEVER", None)
    clean_since = health.last_overflow_at or health.first_ok_at
    # Alive means a good fetch within three intervals (and never less than 30 minutes).
    alive_within = timedelta(seconds=max(3 * source.interval_seconds, 1800))
    if health.last_ok_at is None or now - health.last_ok_at > alive_within:
        return SourceStatus(source, health, "DOWN", clean_since)
    if health.n_overflow:
        return SourceStatus(source, health, "LEAK", clean_since)
    if now - clean_since < window:
        return SourceStatus(source, health, "YOUNG", clean_since)
    return SourceStatus(source, health, "OK", clean_since)


def gate_passed(statuses: Sequence[SourceStatus]) -> bool:
    """True when every source has been alive and clean for the whole window."""
    return bool(statuses) and all(status.verdict == "OK" for status in statuses)


def format_status(
    statuses: Sequence[SourceStatus], now: datetime, *, inactive: Mapping[str, str] | None = None
) -> str:
    """The table, the gate verdict, and the sources not collected here (``inactive``:
    source id -> the environment variable it lacks), which the gate leaves out."""
    header = (
        f"{'source':<22} {'verdict':<7} {'clean_d':>7} {'ok':>5} {'fail':>5} "
        f"{'new':>6} {'chg':>5} {'leak':>4} {'max_gap_min':>11}  last_ok (UTC)"
    )
    lines = [header, "-" * len(header)]
    for status in statuses:
        health = status.health
        gap = "-" if health.max_gap_seconds is None else f"{health.max_gap_seconds / 60:.0f}"
        last_ok = "-" if health.last_ok_at is None else f"{health.last_ok_at:%Y-%m-%d %H:%M}"
        lines.append(
            f"{status.source.id:<22} {status.verdict:<7} {status.clean_days(now):>7.1f} "
            f"{health.n_ok:>5} {health.n_fail:>5} {health.n_new:>6} {health.n_changed:>5} "
            f"{health.n_overflow:>4} {gap:>11}  {last_ok}"
        )
        if health.last_error:
            lines.append(f"{'':<22} last error: {health.last_error[:120]}")
    lines.append("")
    for source_id, missing in sorted((inactive or {}).items()):
        lines.append(f"NOT COLLECTED HERE: {source_id} ({missing} is not set); not part of the gate.")
    if gate_passed(statuses):
        lines.append(f"GATE PASSED: every source alive and clean for {GATE_DAYS} days.")
    else:
        waiting = [status.source.id for status in statuses if status.verdict != "OK"]
        lines.append(
            f"GATE NOT PASSED: {len(waiting)} of {len(statuses)} source(s) not yet "
            f"clean for {GATE_DAYS} days: {', '.join(waiting)}"
        )
    return "\n".join(lines)
