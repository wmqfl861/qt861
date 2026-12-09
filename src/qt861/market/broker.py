"""Broker (MT5) data exported by the local agent: bars, ticks, symbol spec, server time.

The local MT5 agent writes CSV and JSON files into ``<data>/imports/broker/``; the
column contract is in ``docs/broker-export.md``. This module converts broker server
time to UTC and stores the result next to the exchange data:

    market/broker/mt5/klines/<SYMBOL>/1m/<YYYY-MM>.parquet
    market/broker/mt5/ticks/<SYMBOL>/<YYYY-MM-DD>.parquet
    market/broker/mt5/spec/<SYMBOL>.jsonl           (one line per import)

**Server time.** MT5 returns times in the broker's server clock, not UTC, whatever the
Python documentation says. Most brokers run "New York close" time: UTC+2 in winter and
UTC+3 while the US is on daylight saving time, i.e. New York local time plus 7 hours.
The rule is configured per broker (``broker.server_tz`` in settings.yaml) and checked
against the offsets the agent measures (``server_time.csv``); an import stops when the
two disagree, because every bar would otherwise be shifted by an hour.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..clock import utc_now
from .store import SeriesKey, write_parquet

logger = logging.getLogger(__name__)

BROKER_SOURCE = "broker"
NEW_YORK = "America/New_York"
_FIXED_RE = re.compile(r"^(?:fixed:)?([+-])(\d{1,2}):?(\d{2})$")


class ServerTimeError(ValueError):
    pass


# ------------------------------------------------------------------ server clock


@dataclass(frozen=True)
class OffsetCheck:
    measured_at: datetime
    measured: timedelta
    expected: timedelta
    stale: bool

    @property
    def ok(self) -> bool:
        return self.stale or self.measured == self.expected


class ServerClock:
    """Converts broker server wall-clock times to UTC.

    ``rule`` is ``ny_close`` (New York time + 7 h), a fixed offset such as ``+02:00``,
    or an IANA time zone name such as ``Europe/Athens``.
    """

    def __init__(self, rule: str = "ny_close") -> None:
        self.rule = rule.strip()
        if self.rule != "ny_close" and not _FIXED_RE.match(self.rule):
            from zoneinfo import ZoneInfo

            ZoneInfo(self.rule)  # raises for an unknown zone

    def to_utc(self, server_times: pd.Series) -> pd.Series:
        """Naive server wall-clock times -> UTC. Ambiguous or missing hours become NaT."""
        naive = pd.to_datetime(server_times)
        if getattr(naive.dt, "tz", None) is not None:
            raise ServerTimeError("server times must be naive (no time zone attached)")
        fixed = _FIXED_RE.match(self.rule)
        if fixed:
            sign = 1 if fixed.group(1) == "+" else -1
            offset = timedelta(hours=int(fixed.group(2)), minutes=int(fixed.group(3))) * sign
            return (naive - offset).dt.tz_localize("UTC")
        if self.rule == "ny_close":
            local, zone = naive - timedelta(hours=7), NEW_YORK
        else:
            local, zone = naive, self.rule
        try:
            stamped = local.dt.tz_localize(zone, ambiguous="infer", nonexistent="NaT")
        except Exception:  # pandas cannot infer a lone repeated hour: drop it instead
            stamped = local.dt.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
        return stamped.dt.tz_convert("UTC")

    def offset_at(self, moment: datetime) -> timedelta:
        """Server time minus UTC at a UTC instant."""
        fixed = _FIXED_RE.match(self.rule)
        if fixed:
            sign = 1 if fixed.group(1) == "+" else -1
            return timedelta(hours=int(fixed.group(2)), minutes=int(fixed.group(3))) * sign
        from zoneinfo import ZoneInfo

        if self.rule == "ny_close":
            # New York is UTC-5 in winter and UTC-4 in summer: the server is UTC+2 or UTC+3.
            return moment.astimezone(ZoneInfo(NEW_YORK)).utcoffset() + timedelta(hours=7)
        return moment.astimezone(ZoneInfo(self.rule)).utcoffset()

    def check(self, measurements: pd.DataFrame) -> list[OffsetCheck]:
        """Compare measured offsets (see :func:`read_server_time`) with the rule."""
        out = []
        for row in measurements.itertuples(index=False):
            measured_at = row.measured_at_utc.to_pydatetime()
            raw = timedelta(seconds=float(row.raw_offset_seconds))
            rounded = timedelta(minutes=30 * round(raw.total_seconds() / 1800))
            stale = abs((raw - rounded).total_seconds()) > 300
            out.append(OffsetCheck(measured_at, rounded, self.offset_at(measured_at), stale))
        return out


def read_server_time(path: Path) -> pd.DataFrame:
    """``server_time.csv``: ``measured_at_utc`` and ``server_epoch`` (MT5 tick time)."""
    frame = pd.read_csv(path, dtype=str)
    frame.columns = [c.strip().lower() for c in frame.columns]
    for column in ("measured_at_utc", "server_epoch"):
        if column not in frame.columns:
            raise ServerTimeError(f"{path}: missing column {column}")
    measured = pd.to_datetime(frame["measured_at_utc"], utc=True)
    server_epoch = pd.to_numeric(frame["server_epoch"]).astype("float64")
    raw = server_epoch - measured.map(lambda moment: moment.timestamp()).astype("float64")
    return pd.DataFrame({"measured_at_utc": measured, "raw_offset_seconds": raw,
                         "symbol": frame.get("symbol", pd.Series([""] * len(frame)))})


def verify_clock(clock: ServerClock, measurements: pd.DataFrame | None) -> list[OffsetCheck]:
    """Raise when a fresh measurement contradicts the rule; return all checks."""
    if measurements is None or measurements.empty:
        return []
    checks = clock.check(measurements)
    bad = [c for c in checks if not c.ok]
    if bad:
        first = bad[0]
        raise ServerTimeError(
            f"server time rule {clock.rule!r} says UTC{_fmt(first.expected)} at "
            f"{first.measured_at.isoformat()}, the agent measured UTC{_fmt(first.measured)} "
            f"({len(bad)} of {len(checks)} measurements disagree). Fix broker.server_tz."
        )
    return checks


def _fmt(delta: timedelta) -> str:
    minutes = int(delta.total_seconds() // 60)
    sign = "+" if minutes >= 0 else "-"
    return f"{sign}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}"


# ------------------------------------------------------------------------- parse


def _server_times(values: pd.Series) -> pd.Series:
    """Epoch seconds (MT5 ``time``), epoch ms, or text like ``2026.12.09 10:00``."""
    text = values.astype(str).str.strip()
    if text.str.fullmatch(r"\d+(\.\d+)?").all():
        numbers = pd.to_numeric(text)
        top = numbers.max()
        unit = "us" if top > 1e14 else "ms" if top > 1e11 else "s"
        return pd.to_datetime(numbers, unit=unit)  # naive: these are server wall-clock times
    return pd.to_datetime(text.str.replace(".", "-", regex=False), format="mixed")


def read_bars(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str)
    frame.columns = [c.strip().lower() for c in frame.columns]
    required = ("time", "open", "high", "low", "close")
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s) {', '.join(missing)}")
    out = pd.DataFrame({"server_time": _server_times(frame["time"])})
    for column in ("open", "high", "low", "close"):
        out[column] = pd.to_numeric(frame[column]).astype("float64")
    for column in ("tick_volume", "spread", "real_volume"):
        out[column] = pd.to_numeric(frame[column]).astype("float64") if column in frame else np.nan
    return out


def read_ticks(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str)
    frame.columns = [c.strip().lower() for c in frame.columns]
    column = "time_msc" if "time_msc" in frame.columns else "time"
    if column not in frame.columns or "bid" not in frame.columns or "ask" not in frame.columns:
        raise ValueError(f"{path}: needs time_msc (or time), bid and ask")
    out = pd.DataFrame({"server_time": _server_times(frame[column])})
    for name in ("bid", "ask", "last", "volume", "volume_real"):
        out[name] = pd.to_numeric(frame[name]).astype("float64") if name in frame else np.nan
    out["flags"] = pd.to_numeric(frame["flags"]).astype("int64") if "flags" in frame else 0
    return out


# ------------------------------------------------------------------------ import


@dataclass
class ImportReport:
    files: int = 0
    bars: int = 0
    ticks: int = 0
    specs: int = 0
    dropped_ambiguous: int = 0
    checks: int = 0

    def describe(self) -> str:
        text = (f"{self.files} file(s): {self.bars} bars, {self.ticks} ticks, {self.specs} spec(s); "
                f"server time checked against {self.checks} measurement(s)")
        if self.dropped_ambiguous:
            text += f"; {self.dropped_ambiguous} row(s) dropped in DST-ambiguous hours"
        return text


def _merge_partitioned(key: SeriesKey, market_dir: Path, frame: pd.DataFrame, time_col: str,
                       fmt: str, note: dict) -> None:
    folder = key.folder(market_dir)
    for period, part in frame.groupby(frame[time_col].dt.strftime(fmt)):
        path = folder / f"{period}.parquet"
        if path.is_file():
            part = pd.concat([pd.read_parquet(path), part], ignore_index=True)
        part = part.drop_duplicates(time_col, keep="last").sort_values(time_col)
        write_parquet(path, part.reset_index(drop=True), {**note, "rows": len(part)})


def import_folder(folder: Path, market_dir: Path, clock: ServerClock, *, archive: bool = True,
                  broker: str = "mt5", now: datetime | None = None) -> ImportReport:
    """Import every recognised file in the drop folder; move them to ``imported/`` after."""
    folder = Path(folder)
    report = ImportReport()
    now = now or utc_now()
    measurements = None
    time_file = folder / "server_time.csv"
    if time_file.is_file():
        # The agent keeps appending to this file, so it stays in place; a copy of every
        # measurement is kept with the broker data.
        measurements = read_server_time(time_file)
        report.checks = len(verify_clock(clock, measurements))
        history = Path(market_dir) / BROKER_SOURCE / broker / "server_time.parquet"
        if history.is_file():
            measurements = pd.concat([pd.read_parquet(history), measurements], ignore_index=True)
        merged = measurements.drop_duplicates("measured_at_utc").sort_values("measured_at_utc")
        write_parquet(history, merged.reset_index(drop=True), {"server_tz": clock.rule})
    done: list[Path] = []
    for path in sorted(folder.iterdir()):
        name = path.name
        match = re.match(r"^([A-Za-z0-9._#-]+?)_(M1|ticks|spec)(?:_.*)?\.(csv|json)$", name)
        if not match:
            continue
        symbol, kind = match.group(1), match.group(2)
        note = {"source_file": name, "imported_at": now.isoformat(), "server_tz": clock.rule}
        if kind == "M1":
            bars = read_bars(path)
            bars["open_time"] = clock.to_utc(bars["server_time"]).astype("datetime64[ms, UTC]")
            report.dropped_ambiguous += int(bars["open_time"].isna().sum())
            bars = bars.dropna(subset=["open_time"])
            columns = ["open_time", "open", "high", "low", "close", "tick_volume", "spread",
                       "real_volume", "server_time"]
            key = SeriesKey(BROKER_SOURCE, broker, "klines", symbol, "1m")
            _merge_partitioned(key, market_dir, bars[columns], "open_time", "%Y-%m", note)
            report.bars += len(bars)
        elif kind == "ticks":
            ticks = read_ticks(path)
            ticks["time"] = clock.to_utc(ticks["server_time"]).astype("datetime64[ms, UTC]")
            report.dropped_ambiguous += int(ticks["time"].isna().sum())
            ticks = ticks.dropna(subset=["time"])
            # Several ticks can share a millisecond: keep them all, key by (time, sequence).
            ticks["seq"] = ticks.groupby("time").cumcount()
            ticks["time_key"] = ticks["time"].astype("int64") * 1000 + ticks["seq"]
            key = SeriesKey(BROKER_SOURCE, broker, "ticks", symbol)
            columns = ["time", "time_key", "bid", "ask", "last", "volume", "volume_real", "flags",
                       "server_time"]
            _merge_partitioned(key, market_dir, ticks[columns], "time", "%Y-%m-%d", note)
            report.ticks += len(ticks)
        else:
            spec = json.loads(path.read_text(encoding="utf-8"))
            spec_dir = Path(market_dir) / BROKER_SOURCE / broker / "spec"
            spec_dir.mkdir(parents=True, exist_ok=True)
            with (spec_dir / f"{symbol}.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"imported_at": now.isoformat(), "spec": spec},
                                        ensure_ascii=False, sort_keys=True) + "\n")
            report.specs += 1
        report.files += 1
        done.append(path)
    if archive and done:
        target = folder / "imported" / now.strftime("%Y%m%d-%H%M%S")
        target.mkdir(parents=True, exist_ok=True)
        for path in done:
            path.replace(target / path.name)
    return report


def latest_spec(market_dir: Path, symbol: str, broker: str = "mt5") -> dict | None:
    path = Path(market_dir) / BROKER_SOURCE / broker / "spec" / f"{symbol}.jsonl"
    if not path.is_file():
        return None
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return json.loads(lines[-1])["spec"] if lines else None


def broker_key(symbol: str, dataset: str = "klines", broker: str = "mt5") -> SeriesKey:
    return SeriesKey(BROKER_SOURCE, broker, dataset, symbol, "1m" if dataset == "klines" else None)


__all__ = [
    "ImportReport", "OffsetCheck", "ServerClock", "ServerTimeError", "broker_key", "import_folder",
    "latest_spec", "read_bars", "read_server_time", "read_ticks", "verify_clock",
]
