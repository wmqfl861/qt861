"""FRED and ALFRED: macro series with every published vintage.

A backtest must use the number that was published at the time, not today's revised
value. ALFRED keeps every vintage: each observation row carries ``realtime_start`` and
``realtime_end``, the dates between which that value was the current one. Reading "as of"
a decision time means taking, for each date, the newest vintage already visible then.
``realtime_end`` is not used: on a revision day the old vintage ends the day before, while
the new one only becomes visible at its release time, and the old value must stay in view
until then.

Release timing is coarse: FRED dates vintages by day, not by minute. By default a vintage
counts as visible from 00:00 UTC on the day *after* its ``realtime_start``, which never
looks ahead. Series with a known release time can say so in ``RELEASE_TIMES`` and become
visible that same day.

FRED refuses an observations request whose real-time period holds more than 2,000
vintage dates, and daily series have more (DFF had 5,182 in December 2026). The download
therefore lists the vintage dates first and asks for windows of fewer. FRED cuts every
row's real-time period to the window it was asked for, so a value that stayed the same
comes back once per window; rows of one date and value whose periods touch are merged
back into one. After the first download only the rows in force from the newest stored
vintage on are fetched again (``--full`` reads everything).

Needs a free API key in ``FRED_API_KEY`` (https://fred.stlouisfed.org/docs/api/api_key.html).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow.parquet as pq

from ..clock import UTC
from ..collect.base import FetchError
from ..collect.http import HttpClient, redact

FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_VINTAGE_DATES_URL = "https://api.stlouisfed.org/fred/series/vintagedates"
NEW_YORK = ZoneInfo("America/New_York")
#: FRED's limit is 2,000 vintage dates per observations request, and it counts one more
#: than the dates listed in the period (2,000 were refused as "2001"). Kept well below.
MAX_VINTAGES_PER_REQUEST = 1900
EARLIEST = date(1776, 7, 4)
#: FRED's marker for "still current".
LATEST = date(9999, 12, 31)

#: Default series for Bitcoin: policy rate, nominal and real 10y yields, breakevens,
#: broad dollar index, Fed balance sheet, reverse repo, CPI, payrolls, unemployment, M2.
DEFAULT_SERIES = (
    "DFF", "DGS10", "DFII10", "T10YIE", "DTWEXBGS", "WALCL", "RRPONTSYD", "CPIAUCSL",
    "PAYEMS", "UNRATE", "M2SL",
)

#: Release time in New York for series whose publication time is fixed (BLS 08:30).
RELEASE_TIMES: dict[str, time] = {
    "CPIAUCSL": time(8, 30),
    "PAYEMS": time(8, 30),
    "UNRATE": time(8, 30),
}


@dataclass(frozen=True)
class FredSeries:
    series_id: str
    frame: pd.DataFrame  # date, value, realtime_start, realtime_end

    def visible_rows(self, as_of: datetime) -> pd.DataFrame:
        """Vintage rows already published at ``as_of`` (older vintages of a date included;
        :meth:`history_as_of` keeps the newest per date)."""
        frame = self.frame
        if frame.empty:
            return frame
        available = frame["realtime_start"].map(
            lambda day: vintage_visible_at(self.series_id, day)
        )
        return frame[available <= as_of]

    def history_as_of(self, as_of: datetime) -> pd.Series:
        """The whole series as it looked at ``as_of``: observation date -> value."""
        rows = self.visible_rows(as_of).sort_values(["date", "realtime_start"])
        rows = rows.drop_duplicates("date", keep="last")
        return pd.Series(rows["value"].to_numpy(), index=pd.to_datetime(rows["date"]))

    def latest_as_of(self, as_of: datetime) -> tuple[date, float] | None:
        history = self.history_as_of(as_of).dropna()
        if history.empty:
            return None
        return history.index[-1].date(), float(history.iloc[-1])


def vintage_visible_at(series_id: str, realtime_start: date) -> datetime:
    release = RELEASE_TIMES.get(series_id)
    if release is not None:
        local = datetime.combine(realtime_start, release, NEW_YORK)
        return local.astimezone(UTC) + timedelta(minutes=5)
    return datetime.combine(realtime_start + timedelta(days=1), time(0, 0), UTC)


def parse_observations(payload: dict) -> pd.DataFrame:
    rows = []
    for obs in payload.get("observations") or []:
        raw = obs.get("value")
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = float("nan")  # FRED writes "." for a missing value
        rows.append(
            (
                date.fromisoformat(obs["date"]),
                value,
                date.fromisoformat(obs["realtime_start"]),
                date.fromisoformat(obs["realtime_end"]),
            )
        )
    return pd.DataFrame(rows, columns=["date", "value", "realtime_start", "realtime_end"])


def _get_json(http: HttpClient, url: str, params: dict, series_id: str) -> dict:
    response = http.get(url, params=params)
    if response.status != 200:
        raise FetchError(f"FRED HTTP {response.status} for {series_id}: {_error_message(response.content)}",
                         http_status=response.status)
    try:
        payload = json.loads(response.content)
    except ValueError:
        raise FetchError(f"FRED did not return JSON for {series_id}") from None
    if not isinstance(payload, dict):
        raise FetchError(f"unexpected FRED response for {series_id}")
    return payload


def _error_message(content: bytes) -> str:
    """FRED's own reason (``error_message``), without anything that could hold the key."""
    try:
        message = json.loads(content).get("error_message")
    except (ValueError, AttributeError):
        message = None
    text = message or content[:200].decode("utf-8", "replace")
    return redact(" ".join(str(text).split()))[:300]


def vintage_dates(http: HttpClient, series_id: str, api_key: str, start: date = EARLIEST) -> list[date]:
    """The days on which the series changed (a release or a revision), from ``start`` on."""
    dates: set[date] = set()
    offset = 0
    while True:
        payload = _get_json(http, FRED_VINTAGE_DATES_URL, {
            "series_id": series_id, "api_key": api_key, "file_type": "json",
            "realtime_start": start.isoformat(), "realtime_end": LATEST.isoformat(),
            "limit": "10000", "offset": str(offset),
        }, series_id)
        page = [date.fromisoformat(day) for day in payload.get("vintage_dates") or []]
        dates.update(page)
        offset += len(page)
        if not page or offset >= int(payload.get("count") or 0):
            return sorted(dates)


def _windows(dates: list[date], size: int) -> list[tuple[date, date]]:
    """Real-time periods of at most ``size`` vintage dates, each ending the day before the
    next one starts; the last one stays open."""
    chunks = [dates[i:i + size] for i in range(0, len(dates), size)]
    return [(chunk[0], chunks[k + 1][0] - timedelta(days=1) if k + 1 < len(chunks) else LATEST)
            for k, chunk in enumerate(chunks)]


def _observations(http: HttpClient, series_id: str, api_key: str, start: date, end: date,
                  page_size: int) -> pd.DataFrame:
    frames = []
    offset = 0
    while True:
        payload = _get_json(http, FRED_OBSERVATIONS_URL, {
            "series_id": series_id, "api_key": api_key, "file_type": "json",
            "realtime_start": start.isoformat(), "realtime_end": end.isoformat(),
            "limit": str(page_size), "offset": str(offset),
        }, series_id)
        frame = parse_observations(payload)
        frames.append(frame)
        offset += page_size
        if offset >= int(payload.get("count") or 0) or frame.empty:
            return pd.concat(frames, ignore_index=True)


def _next_day(day: date) -> date:
    return day + timedelta(days=1) if day < LATEST else day


def coalesce(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per stretch of time a value was current: rows of the same date and value
    whose real-time periods touch (one ends the day before the next starts) are merged."""
    if frame.empty:
        return frame.reset_index(drop=True)
    frame = frame.sort_values(["date", "realtime_start"], kind="stable").reset_index(drop=True)
    prev_value = frame["value"].shift()
    same_value = frame["value"].eq(prev_value) | (frame["value"].isna() & prev_value.isna())
    touches = frame["realtime_start"].eq(frame["realtime_end"].shift().map(
        lambda day: _next_day(day) if isinstance(day, date) else None))
    continues = frame["date"].eq(frame["date"].shift()) & same_value & touches
    group = (~continues).cumsum()
    merged = frame.groupby(group, sort=False).agg(
        date=("date", "first"), value=("value", "first"),
        realtime_start=("realtime_start", "first"), realtime_end=("realtime_end", "last"))
    return merged.reset_index(drop=True)


def fetch_vintages(
    http: HttpClient, series_id: str, api_key: str | None = None, *, since: date | None = None,
    page_size: int = 100000, window: int = MAX_VINTAGES_PER_REQUEST,
) -> FredSeries:
    """Every vintage of one series; with ``since``, the rows in force from that vintage on
    (their real-time periods start there at the earliest)."""
    api_key = api_key or os.environ.get("FRED_API_KEY")
    if not api_key:
        raise FetchError("FRED_API_KEY is not set")
    dates = vintage_dates(http, series_id, api_key, since or EARLIEST)
    if since is not None:
        dates = [since, *(day for day in dates if day > since)]
    frames = [_observations(http, series_id, api_key, start, end, page_size)
              for start, end in _windows(dates, window)]
    frame = coalesce(pd.concat(frames, ignore_index=True)) if frames else parse_observations({})
    return FredSeries(series_id, frame)


def merge_vintages(stored: pd.DataFrame, fetched: pd.DataFrame, since: date) -> pd.DataFrame:
    """Stored rows as they were before ``since`` plus the rows fetched from ``since`` on.

    Every stored period ends before the newest stored vintage or is still open; an open one
    is cut at ``since``, and where the value did not change since, :func:`coalesce` joins it
    to its continuation again."""
    before = stored[stored["realtime_start"] < since].copy()
    still_open = before["realtime_end"] >= since
    before.loc[still_open, "realtime_end"] = since - timedelta(days=1)
    return coalesce(pd.concat([before, fetched], ignore_index=True))


@dataclass(frozen=True)
class FredUpdate:
    series_id: str
    rows: int
    newest_vintage: date | None
    #: Read from the newest stored vintage on (False: everything was read).
    incremental: bool
    path: Path

    def describe(self) -> str:
        how = "update" if self.incremental else "full"
        return (f"{self.series_id:<10} {self.rows:>7} vintage rows, newest vintage "
                f"{self.newest_vintage or '-'} ({how}) -> {self.path}")


def update_series(http: HttpClient, macro_dir: Path, series_id: str, api_key: str | None = None, *,
                  full: bool = False, window: int = MAX_VINTAGES_PER_REQUEST) -> FredUpdate:
    """Bring one stored series up to date (``full``: download it again from scratch)."""
    stored = None if full else load_series(macro_dir, series_id)
    since = None
    if stored is not None and not stored.frame.empty:
        since = max(stored.frame["realtime_start"])
    fetched = fetch_vintages(http, series_id, api_key, since=since, window=window)
    frame = fetched.frame if since is None else merge_vintages(stored.frame, fetched.frame, since)
    path = save_series(macro_dir, FredSeries(series_id, frame))
    newest = max(frame["realtime_start"]) if len(frame) else None
    return FredUpdate(series_id, len(frame), newest, since is not None, path)


def series_path(macro_dir: Path, series_id: str) -> Path:
    return Path(macro_dir) / "fred" / f"{series_id}.parquet"


def save_series(macro_dir: Path, series: FredSeries) -> Path:
    path = series_path(macro_dir, series.series_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    series.frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def load_series(macro_dir: Path, series_id: str) -> FredSeries | None:
    path = series_path(macro_dir, series_id)
    if not path.is_file():
        return None
    # pyarrow returns date32 columns as datetime.date objects, which also keeps the
    # 9999-12-31 "still current" marker that a nanosecond timestamp could not hold.
    frame = pq.read_table(path).to_pandas(date_as_object=True)
    return FredSeries(series_id, frame)
