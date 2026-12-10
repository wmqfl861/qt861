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
from ..collect.http import HttpClient

FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
NEW_YORK = ZoneInfo("America/New_York")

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


def fetch_vintages(
    http: HttpClient, series_id: str, api_key: str | None = None, *, page_size: int = 100000
) -> FredSeries:
    """Download every vintage of one series."""
    api_key = api_key or os.environ.get("FRED_API_KEY")
    if not api_key:
        raise FetchError("FRED_API_KEY is not set")
    frames = []
    offset = 0
    while True:
        params = {
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "realtime_start": "1776-07-04",
            "realtime_end": "9999-12-31",
            "limit": str(page_size),
            "offset": str(offset),
        }
        response = http.get(FRED_OBSERVATIONS_URL, params=params)
        if response.status != 200:
            raise FetchError(f"FRED HTTP {response.status} for {series_id}", http_status=response.status)
        payload = json.loads(response.content)
        frame = parse_observations(payload)
        frames.append(frame)
        count = int(payload.get("count") or 0)
        offset += page_size
        if offset >= count or frame.empty:
            break
    frame = pd.concat(frames, ignore_index=True) if frames else parse_observations({})
    return FredSeries(series_id, frame)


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
