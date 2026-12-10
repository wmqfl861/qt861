"""Parquet layout for market data, and the reads every other module goes through.

Layout under ``<data>/market``::

    <source>/<market>/<dataset>/<symbol>[/<interval>]/<YYYY-MM>.parquet      archive, monthly
    <source>/<market>/<dataset>/<symbol>[/<interval>]/<YYYY-MM-DD>.parquet   archive, daily
    <source>/<market>/<dataset>/<symbol>[/<interval>]/live/<YYYY-MM-DD>.parquet   REST sync

Archive files are the official history; ``live`` files hold what the REST sync fetched
since. Readers combine both and keep the archive row when the two overlap.

Every time column is a UTC timestamp. Bars are keyed by ``open_time``; a bar becomes
usable at ``close_time`` (its open time plus the interval), never earlier.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..clock import UTC

LIVE_DIR = "live"
_PERIOD_RE = re.compile(r"^(\d{4}-\d{2})(-\d{2})?$")

KLINE_COLUMNS = (
    "open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
    "count", "taker_buy_volume", "taker_buy_quote_volume",
)

INTERVALS = {
    "1s": timedelta(seconds=1), "1m": timedelta(minutes=1), "3m": timedelta(minutes=3),
    "5m": timedelta(minutes=5), "15m": timedelta(minutes=15), "30m": timedelta(minutes=30),
    "1h": timedelta(hours=1), "2h": timedelta(hours=2), "4h": timedelta(hours=4),
    "6h": timedelta(hours=6), "8h": timedelta(hours=8), "12h": timedelta(hours=12),
    "1d": timedelta(days=1),
}


@dataclass(frozen=True)
class SeriesKey:
    """One stored series, e.g. Binance spot 1m klines of BTCUSDT."""

    source: str
    market: str
    dataset: str
    symbol: str
    interval: str | None = None

    def folder(self, market_dir: Path) -> Path:
        path = Path(market_dir) / self.source / self.market / self.dataset / self.symbol
        return path / self.interval if self.interval else path

    def live_folder(self, market_dir: Path) -> Path:
        return self.folder(market_dir) / LIVE_DIR

    def describe(self) -> str:
        parts = [self.source, self.market, self.dataset, self.symbol]
        if self.interval:
            parts.append(self.interval)
        return "/".join(parts)


# ----------------------------------------------------------------------- writing


def write_parquet(path: Path, frame: pd.DataFrame, metadata: dict | None = None) -> None:
    """Write atomically (temporary file, then replace) with JSON metadata attached."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    if metadata:
        merged = dict(table.schema.metadata or {})
        merged[b"qt861"] = json.dumps(metadata, sort_keys=True, default=str).encode("utf-8")
        table = table.replace_schema_metadata(merged)
    temp = path.with_name(path.name + ".tmp")
    pq.write_table(table, temp, compression="zstd")
    replace_with_retry(temp, path)


def read_metadata(path: Path) -> dict:
    meta = pq.read_schema(path).metadata or {}
    raw = meta.get(b"qt861")
    return json.loads(raw) if raw else {}


def replace_with_retry(temp: Path, target: Path, attempts: int = 10) -> None:
    """``os.replace`` fails on Windows while a reader holds the target: retry briefly."""
    for attempt in range(attempts):
        try:
            os.replace(temp, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.2)


def merge_live(
    key: SeriesKey, market_dir: Path, frame: pd.DataFrame, time_col: str, *, source_note: str
) -> int:
    """Merge freshly fetched rows into the live day files. Returns rows written or replaced.

    Rows are bucketed by the UTC day of ``time_col``; within a day a newer fetch replaces
    an older row with the same time (exchanges revise the last bar until it closes).
    """
    if frame.empty:
        return 0
    frame = frame.copy()
    days = frame[time_col].dt.strftime("%Y-%m-%d")
    written = 0
    for day, part in frame.groupby(days):
        path = key.live_folder(market_dir) / f"{day}.parquet"
        if path.is_file():
            part = pd.concat([pd.read_parquet(path), part], ignore_index=True)
        part = part.drop_duplicates(time_col, keep="last").sort_values(time_col)
        write_parquet(path, part, {"source": source_note, "kind": "live", "day": day})
        written += len(part)
    return written


# ----------------------------------------------------------------------- reading


def _period_bounds(name: str) -> tuple[datetime, datetime] | None:
    match = _PERIOD_RE.match(name)
    if not match:
        return None
    if match.group(2):
        day = date.fromisoformat(name)
        start = datetime(day.year, day.month, day.day, tzinfo=UTC)
        return start, start + timedelta(days=1)
    year, month = (int(part) for part in match.group(1).split("-"))
    start = datetime(year, month, 1, tzinfo=UTC)
    end = datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=UTC)
    return start, end


def series_files(
    key: SeriesKey, market_dir: Path, start: datetime | None = None, end: datetime | None = None
) -> list[tuple[Path, bool]]:
    """Files of a series that can hold rows in ``[start, end)``: ``(path, is_live)``.

    File names are periods, so whole months or days outside the range are skipped
    without opening them. A day or month starting before ``start`` may still hold rows
    inside the range and is kept.
    """
    found: list[tuple[Path, bool]] = []
    for folder, is_live in ((key.folder(market_dir), False), (key.live_folder(market_dir), True)):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.parquet")):
            bounds = _period_bounds(path.stem)
            if bounds is None:
                continue
            first, after = bounds
            if start is not None and after <= start - timedelta(days=1):
                continue  # one day of slack: rows may be stamped just before the boundary
            if end is not None and first >= end:
                continue
            found.append((path, is_live))
    return found


#: Datasets where several rows can share a timestamp, and the column that tells them apart.
UNIQUE_COLUMNS = {"aggTrades": "agg_trade_id", "ticks": "time_key"}


def load_series(
    key: SeriesKey,
    market_dir: Path,
    time_col: str,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    columns: list[str] | None = None,
    unique_col: str | None = None,
) -> pd.DataFrame:
    """Rows with ``start <= time_col < end``, archive preferred over live, sorted by time.

    Duplicates are dropped on ``unique_col`` (by default the dataset's entry in
    :data:`UNIQUE_COLUMNS`, else the time column): trades and ticks can share a
    millisecond and must all be kept.
    """
    unique_col = unique_col or UNIQUE_COLUMNS.get(key.dataset)
    if columns is not None and unique_col is not None and unique_col not in columns:
        columns = [*columns, unique_col]
    files = series_files(key, market_dir, start, end)
    if not files:
        return pd.DataFrame(columns=columns or [time_col])
    frames = []
    for path, is_live in files:
        part = pd.read_parquet(path, columns=columns)
        if part.empty:
            continue
        part["_live"] = is_live
        frames.append(part)
    if not frames:
        return pd.DataFrame(columns=columns or [time_col])
    frame = pd.concat(frames, ignore_index=True)
    frame[time_col] = pd.to_datetime(frame[time_col], utc=True)
    if start is not None:
        frame = frame[frame[time_col] >= pd.Timestamp(start)]
    if end is not None:
        frame = frame[frame[time_col] < pd.Timestamp(end)]
    if unique_col is not None and unique_col in frame.columns:
        frame = frame.sort_values([time_col, unique_col, "_live"]).drop_duplicates(unique_col, keep="first")
    else:
        frame = frame.sort_values([time_col, "_live"]).drop_duplicates(time_col, keep="first")
    return frame.drop(columns="_live").reset_index(drop=True)


def load_bars(
    market_dir: Path,
    *,
    source: str = "binance",
    market: str = "spot",
    symbol: str = "BTCUSDT",
    interval: str = "1m",
    start: datetime | None = None,
    end: datetime | None = None,
) -> pd.DataFrame:
    """OHLCV bars with ``open_time`` in ``[start, end)``."""
    key = SeriesKey(source, market, "klines", symbol, interval)
    return load_series(key, market_dir, "open_time", start=start, end=end)


def completed_bars(bars: pd.DataFrame, as_of: datetime, interval: str) -> pd.DataFrame:
    """Only bars that had closed by ``as_of``: the rest did not exist yet at that time."""
    if bars.empty:
        return bars
    width = pd.Timedelta(INTERVALS[interval])
    return bars[bars["open_time"] + width <= pd.Timestamp(as_of)]


def resample_bars(bars: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Aggregate bars to a coarser interval (``"1h"``, ``"4h"``, ``"1D"``), labels on the left."""
    if bars.empty:
        return bars
    frame = bars.set_index("open_time")
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    for column in ("volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume"):
        if column in frame.columns:
            agg[column] = "sum"
    out = frame.resample(rule, label="left", closed="left").agg(agg)
    out = out.dropna(subset=["open"]).reset_index()
    return out


def coverage(frame: pd.DataFrame, time_col: str, interval: str) -> dict:
    """First and last row, expected versus present rows, and the largest hole."""
    if frame.empty:
        return {"rows": 0}
    times = pd.to_datetime(frame[time_col], utc=True).sort_values()
    step = pd.Timedelta(INTERVALS[interval]) if interval in INTERVALS else None
    gaps = times.diff().dropna()
    report = {
        "rows": int(len(times)),
        "first": times.iloc[0].isoformat(),
        "last": times.iloc[-1].isoformat(),
        "largest_gap": str(gaps.max()) if not gaps.empty else "0",
    }
    if step is not None:
        expected = int((times.iloc[-1] - times.iloc[0]) / step) + 1
        report["expected"] = expected
        report["missing"] = max(expected - int(times.nunique()), 0)
    return report


def latest_time(key: SeriesKey, market_dir: Path, time_col: str) -> pd.Timestamp | None:
    """Newest stored time of a series (archive or live), reading only the newest files."""
    files = series_files(key, market_dir)
    if not files:
        return None
    ranked = sorted(files, key=lambda item: _period_bounds(item[0].stem)[1], reverse=True)
    newest = None
    for path, _ in ranked[:3]:
        column = pd.read_parquet(path, columns=[time_col])[time_col]
        if column.empty:
            continue
        value = pd.to_datetime(column, utc=True).max()
        newest = value if newest is None or value > newest else newest
    return newest


def compare_overlap(
    key: SeriesKey, market_dir: Path, time_col: str, columns: list[str]
) -> dict[str, float]:
    """Median relative difference between live and archive rows at the same times.

    Used to confirm that the REST sync and the archive describe the same quantity
    (the futures ``metrics`` columns are mapped from five REST endpoints).
    """
    archive, live = [], []
    for path, is_live in series_files(key, market_dir):
        (live if is_live else archive).append(pd.read_parquet(path, columns=[time_col, *columns]))
    if not archive or not live:
        return {}
    joined = pd.concat(archive).merge(pd.concat(live), on=time_col, suffixes=("_a", "_l"))
    out: dict[str, float] = {"rows": float(len(joined))}
    for column in columns:
        a, b = joined[f"{column}_a"].astype(float), joined[f"{column}_l"].astype(float)
        scale = a.abs().where(a.abs() > 0)
        out[column] = float(((a - b).abs() / scale).median()) if len(joined) else float("nan")
    return out
