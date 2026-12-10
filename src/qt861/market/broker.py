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
from collections.abc import Sequence
from dataclasses import dataclass, field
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


#: A measurement that disagrees with the rule is tolerated when the rule itself changes
#: offset within this long of it: brokers often switch their clock at the weekend restart
#: rather than at 02:00 New York time, and an hourly measurement may use a tick from just
#: before the switch.
SWITCH_TOLERANCE = timedelta(hours=48)
#: Measurements always checked, whatever the file's time range: the rule must hold now.
RECENT_CHECK = timedelta(days=7)
#: Measurements this close to a file's time range are checked for that file.
RANGE_MARGIN = timedelta(days=2)
#: Timestamps outside this range are damaged rows (e.g. a truncated last line read as 1970).
EARLIEST_PLAUSIBLE = datetime(2000, 1, 1)


@dataclass(frozen=True)
class OffsetCheck:
    measured_at: datetime
    measured: timedelta
    expected: timedelta
    stale: bool
    near_switch: bool = False

    @property
    def ok(self) -> bool:
        return self.stale or self.measured == self.expected or self.near_switch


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
            expected = self.offset_at(measured_at)
            near = rounded != expected and rounded in (
                self.offset_at(measured_at - SWITCH_TOLERANCE), self.offset_at(measured_at + SWITCH_TOLERANCE))
            out.append(OffsetCheck(measured_at, rounded, expected, stale, near))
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


def relevant_measurements(measurements: pd.DataFrame | None, *, start: datetime | None = None,
                          end: datetime | None = None, now: datetime | None = None) -> pd.DataFrame | None:
    """The measurements that bear on data in ``[start, end]``: those near that range, and
    the recent ones (the rule must hold now). One old odd measurement then never blocks
    imports of unrelated months."""
    if measurements is None or measurements.empty:
        return measurements
    times = pd.to_datetime(measurements["measured_at_utc"], utc=True)
    mask = times >= pd.Timestamp(now or utc_now()) - RECENT_CHECK
    if start is not None and end is not None:
        mask |= (times >= pd.Timestamp(start) - RANGE_MARGIN) & (times <= pd.Timestamp(end) + RANGE_MARGIN)
    return measurements[mask]


def load_measurements(drop_folder: Path | None, market_dir: Path, broker: str = "mt5") -> pd.DataFrame | None:
    """Every stored measurement plus the agent's current ``server_time.csv`` (not written)."""
    frames = []
    history = Path(market_dir) / BROKER_SOURCE / broker / "server_time.parquet"
    if history.is_file():
        frames.append(pd.read_parquet(history))
    current = Path(drop_folder) / "server_time.csv" if drop_folder is not None else None
    if current is not None and current.is_file():
        frames.append(read_server_time(current))
    if not frames:
        return None
    merged = pd.concat(frames, ignore_index=True)
    return merged.drop_duplicates("measured_at_utc").sort_values("measured_at_utc").reset_index(drop=True)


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
    """Epoch seconds (MT5 ``time``), epoch ms, or text like ``2026.12.09 10:00``.

    Unreadable values become NaT (and the row is dropped later)."""
    text = values.astype(str).str.strip()
    if text.str.fullmatch(r"\d+(\.\d+)?").all():
        numbers = pd.to_numeric(text)
        top = numbers.max()
        unit = "us" if top > 1e14 else "ms" if top > 1e11 else "s"
        return pd.to_datetime(numbers, unit=unit)  # naive: these are server wall-clock times
    return pd.to_datetime(text.str.replace(".", "-", regex=False), format="mixed", errors="coerce")


def _number(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce").astype("float64")


def _plausible(out: pd.DataFrame, required: Sequence[str], now: datetime | None) -> pd.DataFrame:
    """Drop damaged rows: a missing price, or a time no export can have (a line cut off
    while the agent was still writing becomes a 1970 timestamp)."""
    latest = (now or utc_now()).replace(tzinfo=None) + timedelta(days=2)
    times = out["server_time"]
    good = out[list(required)].notna().all(axis=1) & times.notna()
    good &= (times >= EARLIEST_PLAUSIBLE) & (times <= latest)
    return out[good].reset_index(drop=True)


def read_bars(path: Path, *, now: datetime | None = None) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    frame.columns = [c.strip().lower() for c in frame.columns]
    required = ("time", "open", "high", "low", "close")
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s) {', '.join(missing)}")
    frame = frame[frame["time"].notna()]
    out = pd.DataFrame({"server_time": _server_times(frame["time"])})
    for column in ("open", "high", "low", "close", "tick_volume", "spread", "real_volume"):
        out[column] = _number(frame, column).to_numpy()
    return _plausible(out, ("open", "high", "low", "close"), now)


def read_ticks(path: Path, *, now: datetime | None = None) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    frame.columns = [c.strip().lower() for c in frame.columns]
    column = "time_msc" if "time_msc" in frame.columns else "time"
    if column not in frame.columns or "bid" not in frame.columns or "ask" not in frame.columns:
        raise ValueError(f"{path}: needs time_msc (or time), bid and ask")
    frame = frame[frame[column].notna()]
    out = pd.DataFrame({"server_time": _server_times(frame[column])})
    for name in ("bid", "ask", "last", "volume", "volume_real"):
        out[name] = _number(frame, name).to_numpy()
    out["flags"] = _number(frame, "flags").fillna(0).astype("int64").to_numpy() if "flags" in frame else 0
    return _plausible(out, ("bid", "ask"), now)


# ------------------------------------------------------------------------ import


@dataclass
class ImportReport:
    files: int = 0
    bars: int = 0
    ticks: int = 0
    specs: int = 0
    dropped_ambiguous: int = 0
    #: distinct server-time measurements the rule was checked against
    checks: int = 0
    #: ``(file name, error)`` of files moved to ``imported/failed/`` instead.
    failed: list = field(default_factory=list)
    _checked: set = field(default_factory=set, repr=False)

    def note_checks(self, checks: list[OffsetCheck]) -> None:
        self._checked.update(c.measured_at for c in checks)
        self.checks = len(self._checked)

    def describe(self) -> str:
        text = (f"{self.files} file(s): {self.bars} bars, {self.ticks} ticks, {self.specs} spec(s); "
                f"server time checked against {self.checks} measurement(s)")
        if self.dropped_ambiguous:
            text += f"; {self.dropped_ambiguous} row(s) dropped in DST-ambiguous hours"
        if self.failed:
            text += f"; {len(self.failed)} file(s) failed: " + "; ".join(f"{n}: {e}" for n, e in self.failed)
        return text


def _merge_partitioned(key: SeriesKey, market_dir: Path, frame: pd.DataFrame, time_col: str,
                       fmt: str, note: dict, unique_col: str | None = None) -> None:
    folder = key.folder(market_dir)
    for period, part in frame.groupby(frame[time_col].dt.strftime(fmt)):
        path = folder / f"{period}.parquet"
        if path.is_file():
            part = pd.concat([pd.read_parquet(path), part], ignore_index=True)
        part = part.drop_duplicates(unique_col or time_col, keep="last").sort_values(
            [time_col, unique_col] if unique_col else time_col)
        write_parquet(path, part.reset_index(drop=True), {**note, "rows": len(part)})


def _check_file_clock(clock: ServerClock, measurements: pd.DataFrame | None, utc_times: pd.Series,
                      now: datetime) -> list[OffsetCheck]:
    """Check the rule against the measurements that bear on one file's time range."""
    times = utc_times.dropna()
    start, end = (times.min(), times.max()) if len(times) else (None, None)
    relevant = relevant_measurements(measurements, start=start, end=end, now=now)
    return verify_clock(clock, relevant)


def import_folder(folder: Path, market_dir: Path, clock: ServerClock, *, archive: bool = True,
                  broker: str = "mt5", now: datetime | None = None) -> ImportReport:
    """Import every recognised file in the drop folder; move them to ``imported/`` after."""
    folder = Path(folder)
    report = ImportReport()
    now = now or utc_now()
    time_file = folder / "server_time.csv"
    if time_file.is_file():
        # The agent keeps appending to this file, so it stays in place; a copy of every
        # measurement is kept with the broker data.
        history = Path(market_dir) / BROKER_SOURCE / broker / "server_time.parquet"
        merged = load_measurements(folder, market_dir, broker)
        write_parquet(history, merged, {"server_tz": clock.rule})
    measurements = load_measurements(None, market_dir, broker)
    # The rule must hold now; a measurement long ago only matters for data from then.
    report.note_checks(verify_clock(clock, relevant_measurements(measurements, now=now)))
    done: list[Path] = []
    failed: list[Path] = []
    for path in sorted(folder.iterdir()):
        name = path.name
        match = re.match(r"^([A-Za-z0-9._#-]+?)_(M1|ticks|spec)(?:_.*)?\.(csv|json)$", name)
        if not match:
            continue
        symbol, kind = match.group(1), match.group(2)
        note = {"source_file": name, "imported_at": now.isoformat(), "server_tz": clock.rule}
        try:
            # One damaged file must not hold up the files after it: it is set aside.
            _import_file(path, kind, symbol, clock, measurements, market_dir, broker, note, now, report)
        except Exception as exc:
            report.failed.append((name, f"{type(exc).__name__}: {exc}"[:300]))
            failed.append(path)
            continue
        report.files += 1
        done.append(path)
    stamp = now.strftime("%Y%m%d-%H%M%S")
    if archive and done:
        target = folder / "imported" / stamp
        target.mkdir(parents=True, exist_ok=True)
        for path in done:
            path.replace(target / path.name)
    if failed:
        target = folder / "imported" / "failed" / stamp
        target.mkdir(parents=True, exist_ok=True)
        for path, (_, error) in zip(failed, report.failed, strict=True):
            path.replace(target / path.name)
            (target / (path.name + ".error.txt")).write_text(error + "\n", encoding="utf-8")
    return report


def _import_file(path: Path, kind: str, symbol: str, clock: ServerClock, measurements, market_dir: Path,
                 broker: str, note: dict, now: datetime, report: ImportReport) -> None:
    if kind == "M1":
        bars = read_bars(path, now=now)
        bars["open_time"] = clock.to_utc(bars["server_time"]).astype("datetime64[ms, UTC]")
        report.note_checks(_check_file_clock(clock, measurements, bars["open_time"], now))
        report.dropped_ambiguous += int(bars["open_time"].isna().sum())
        bars = bars.dropna(subset=["open_time"])
        columns = ["open_time", "open", "high", "low", "close", "tick_volume", "spread",
                   "real_volume", "server_time"]
        key = SeriesKey(BROKER_SOURCE, broker, "klines", symbol, "1m")
        _merge_partitioned(key, market_dir, bars[columns], "open_time", "%Y-%m", note)
        report.bars += len(bars)
    elif kind == "ticks":
        ticks = read_ticks(path, now=now)
        ticks["time"] = clock.to_utc(ticks["server_time"]).astype("datetime64[ms, UTC]")
        report.note_checks(_check_file_clock(clock, measurements, ticks["time"], now))
        report.dropped_ambiguous += int(ticks["time"].isna().sum())
        ticks = ticks.dropna(subset=["time"])
        # Several ticks can share a millisecond: keep them all, key by (time, sequence).
        ticks["seq"] = ticks.groupby("time").cumcount()
        ticks["time_key"] = ticks["time"].astype("int64") * 1000 + ticks["seq"]
        key = SeriesKey(BROKER_SOURCE, broker, "ticks", symbol)
        columns = ["time", "time_key", "bid", "ask", "last", "volume", "volume_real", "flags",
                   "server_time"]
        _merge_partitioned(key, market_dir, ticks[columns], "time", "%Y-%m-%d", note, unique_col="time_key")
        report.ticks += len(ticks)
    else:
        spec = json.loads(path.read_text(encoding="utf-8"))
        spec_dir = Path(market_dir) / BROKER_SOURCE / broker / "spec"
        spec_dir.mkdir(parents=True, exist_ok=True)
        with (spec_dir / f"{symbol}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"imported_at": now.isoformat(), "spec": spec},
                                    ensure_ascii=False, sort_keys=True) + "\n")
        report.specs += 1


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
    "latest_spec", "load_measurements", "read_bars", "read_server_time", "read_ticks", "relevant_measurements",
    "verify_clock",
]
