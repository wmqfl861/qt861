"""Economic calendar exported from MT5 by the local agent.

The local agent reads ``CalendarValueHistory`` on the MT5 machine and writes CSV files into
``<data>/imports/calendar/``. The column contract is in ``docs/broker-export.md``. This
module merges those files into one Parquet table keyed by ``value_id``.

Time discipline for replays:

* the *schedule* of an event (name, time, importance, forecast) counts as known from the
  moment it was first imported, or, for history imported after the fact, from
  ``SCHEDULE_LEAD`` before the event;
* the *actual* value counts as known ``RELEASE_DELAY`` after the event time.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from ..clock import UTC, from_iso, to_iso

REQUIRED = ("value_id", "event_name")
COLUMNS = (
    "value_id", "event_id", "event_code", "event_name", "country_code", "currency",
    "importance", "time_utc", "period", "revision", "actual", "forecast", "previous",
    "revised_previous", "unit", "multiplier",
)
NUMERIC = ("actual", "forecast", "previous", "revised_previous", "importance", "revision")
SCHEDULE_LEAD = timedelta(days=7)
RELEASE_DELAY = timedelta(minutes=5)
_IMPORTANCE_WORDS = {"none": 0, "low": 1, "moderate": 2, "medium": 2, "high": 3}


def calendar_path(macro_dir: Path) -> Path:
    return Path(macro_dir) / "calendar" / "mt5_calendar.parquet"


def read_export(path: str | os.PathLike, clock=None) -> pd.DataFrame:
    """Read one exported CSV into the canonical columns.

    MT5 calendar functions work in trade-server time. The agent may write ``time_utc``
    itself, or pass the raw ``time_server`` and let ``clock`` (a
    :class:`qt861.market.broker.ServerClock`) convert it.
    """
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.columns = [column.strip().lower() for column in frame.columns]
    missing = [column for column in REQUIRED if column not in frame.columns]
    if "time_utc" not in frame.columns and "time_server" not in frame.columns:
        missing.append("time_utc (or time_server)")
    if missing:
        raise ValueError(f"{path}: missing column(s) {', '.join(missing)}")
    if "time_utc" not in frame.columns or (frame["time_utc"] == "").all():
        if clock is None:
            raise ValueError(f"{path}: only time_server given, and no server clock to convert it")
        server = pd.to_datetime(frame["time_server"].str.replace(".", "-", regex=False), format="mixed")
        frame["time_utc"] = clock.to_utc(server).map(lambda t: "" if pd.isna(t) else t.isoformat())
        frame = frame[frame["time_utc"] != ""]
    for column in COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    frame = frame[list(COLUMNS)].copy()
    frame["importance"] = frame["importance"].map(_importance)
    for column in NUMERIC:
        if column != "importance":
            frame[column] = pd.to_numeric(frame[column].replace("", None), errors="coerce")
    frame["time_utc"] = frame["time_utc"].map(lambda value: to_iso(from_iso(_with_zone(value))))
    frame["value_id"] = frame["value_id"].astype(str).str.strip()
    return frame


def _with_zone(value: str) -> str:
    value = str(value).strip().replace(" ", "T")
    if value.endswith(("Z", "z")) or "+" in value[10:] or value[10:].count("-"):
        return value
    return value + "Z"  # the contract says UTC; a bare timestamp is read as UTC


def _importance(value) -> float:
    text = str(value).strip().lower()
    if text in _IMPORTANCE_WORDS:
        return float(_IMPORTANCE_WORDS[text])
    try:
        return float(text)
    except ValueError:
        return float("nan")


def merge_exports(
    macro_dir: Path, files: list[Path], *, imported_at: datetime, live: bool = True, clock=None
) -> int:
    """Merge exported files into the table. Returns how many rows changed or were added.

    ``live`` says the export reflects the calendar as it stands now (scheduled imports);
    history exported after the fact passes ``live=False`` so its schedule visibility is
    estimated with :data:`SCHEDULE_LEAD` instead of the import time.
    """
    target = calendar_path(macro_dir)
    current = pd.read_parquet(target) if target.is_file() else None
    incoming = pd.concat([read_export(path, clock) for path in files], ignore_index=True)
    incoming = incoming.drop_duplicates("value_id", keep="last")
    stamp = to_iso(imported_at)
    incoming["first_imported_at"] = stamp if live else ""
    incoming["last_imported_at"] = stamp
    if current is None or current.empty:
        merged = incoming
        changed = len(incoming)
    else:
        current = current.set_index("value_id")
        incoming = incoming.set_index("value_id")
        keep_first = current["first_imported_at"].reindex(incoming.index)
        incoming["first_imported_at"] = keep_first.where(
            keep_first.notna() & (keep_first != ""), incoming["first_imported_at"]
        )
        compare = [c for c in COLUMNS if c != "value_id"]
        common = incoming.index.intersection(current.index)
        before = current.loc[common, compare].astype(str)
        after = incoming.loc[common, compare].astype(str)
        changed = int((before != after).any(axis=1).sum()) + len(incoming.index.difference(current.index))
        merged = pd.concat([current.drop(index=common), incoming]).reset_index()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".parquet.tmp")
    merged.sort_values("time_utc").to_parquet(tmp, index=False)
    os.replace(tmp, target)
    return changed


def load_calendar(macro_dir: Path) -> pd.DataFrame:
    path = calendar_path(macro_dir)
    if not path.is_file():
        return pd.DataFrame(columns=list(COLUMNS) + ["first_imported_at", "last_imported_at"])
    return pd.read_parquet(path)


def _schedule_known_at(row) -> datetime:
    event_time = from_iso(row["time_utc"])
    first = row.get("first_imported_at") or ""
    if first:
        return min(from_iso(first), event_time)
    return event_time - SCHEDULE_LEAD


def upcoming_events(
    calendar: pd.DataFrame,
    as_of: datetime,
    *,
    hours: float = 72,
    currencies: tuple[str, ...] = (),
    min_importance: float = 2,
) -> pd.DataFrame:
    """Events scheduled in ``(as_of, as_of + hours]`` that were known at ``as_of``."""
    if calendar.empty:
        return calendar
    times = calendar["time_utc"].map(from_iso)
    mask = (times > as_of) & (times <= as_of + timedelta(hours=hours))
    mask &= calendar["importance"].fillna(0) >= min_importance
    if currencies:
        mask &= calendar["currency"].str.upper().isin([c.upper() for c in currencies])
    rows = calendar[mask].copy()
    if rows.empty:
        return rows
    known = rows.apply(_schedule_known_at, axis=1)
    rows = rows[known <= as_of]
    # The actual value is in the future: never hand it to a replay.
    rows["actual"] = float("nan")
    return rows.sort_values("time_utc")


def recent_releases(
    calendar: pd.DataFrame,
    as_of: datetime,
    *,
    hours: float = 24,
    currencies: tuple[str, ...] = (),
    min_importance: float = 2,
) -> pd.DataFrame:
    """Releases whose actual value was visible at ``as_of``, with the surprise."""
    if calendar.empty:
        return calendar
    times = calendar["time_utc"].map(from_iso)
    visible = times + RELEASE_DELAY <= as_of
    mask = visible & (times > as_of - timedelta(hours=hours)) & calendar["actual"].notna()
    mask &= calendar["importance"].fillna(0) >= min_importance
    if currencies:
        mask &= calendar["currency"].str.upper().isin([c.upper() for c in currencies])
    rows = calendar[mask].copy()
    rows["surprise"] = rows["actual"] - rows["forecast"]
    return rows.sort_values("time_utc")


def now_utc() -> datetime:
    return datetime.now(UTC)
