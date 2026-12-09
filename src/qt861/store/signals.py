"""The signal table: the only interface between research and execution.

Research writes one *run* per decision time, with one score per horizon. Execution reads
the ``signal_table`` view (or its CSV export) and nothing else. Rows are frozen once
written: triggers reject every update and delete, so the live rows are an honest forward
record of what the system said at the time.

See ``docs/signal-table.md`` for the contract as the execution side reads it.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sqlite3
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from ..clock import from_iso, opt_iso, to_iso, utc_now

SCHEMA_VERSION = 1
HORIZONS = ("1d", "1w", "1m")
MODES = ("live", "replay")
#: What produced the run: the 4-hourly rolling synthesis, the daily deep synthesis, the
#: code-only bottom-up aggregate of item scores, or a blend of these.
KINDS = ("rolling", "daily", "bottom_up", "blend")

#: A row may claim ``mode = live`` only if it is written within this lag of its ``as_of``.
MAX_LIVE_LAG = timedelta(hours=1)

EXPORT_COLUMNS = (
    "as_of", "instrument", "kind", "horizon", "score", "conviction", "event_risk", "regime",
    "valid_until", "mode", "schema_version", "model_id", "prompt_version", "run_id",
    "created_at",
)

_SCHEMA = """
CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE signal_runs (
    run_id            TEXT PRIMARY KEY,
    as_of             TEXT    NOT NULL,
    instrument        TEXT    NOT NULL,
    kind              TEXT    NOT NULL CHECK (kind IN ('rolling', 'daily', 'bottom_up', 'blend')),
    mode              TEXT    NOT NULL CHECK (mode IN ('live', 'replay')),
    schema_version    INTEGER NOT NULL,
    model_id          TEXT    NOT NULL,
    prompt_version    TEXT    NOT NULL,
    valid_until       TEXT    NOT NULL,
    max_input_seen_at TEXT,
    regime            TEXT,
    event_risk        REAL CHECK (event_risk IS NULL OR event_risk BETWEEN 0 AND 1),
    novelty           REAL CHECK (novelty IS NULL OR novelty BETWEEN 0 AND 1),
    attention_z       REAL,
    dispersion        REAL CHECK (dispersion IS NULL OR dispersion BETWEEN 0 AND 1),
    rationale         TEXT,
    extra_json        TEXT,
    created_at        TEXT    NOT NULL,
    UNIQUE (instrument, as_of, kind, mode, model_id, prompt_version)
);
CREATE INDEX idx_signal_runs_lookup ON signal_runs(instrument, mode, kind, as_of);

CREATE TABLE signals (
    run_id     TEXT NOT NULL REFERENCES signal_runs(run_id),
    horizon    TEXT NOT NULL CHECK (horizon IN ('1d', '1w', '1m')),
    score      REAL NOT NULL CHECK (score BETWEEN -1 AND 1),
    conviction REAL NOT NULL CHECK (conviction BETWEEN 0 AND 1),
    PRIMARY KEY (run_id, horizon)
);

CREATE TRIGGER signal_runs_no_update BEFORE UPDATE ON signal_runs
BEGIN SELECT RAISE(ABORT, 'signal_runs is append-only'); END;
CREATE TRIGGER signal_runs_no_delete BEFORE DELETE ON signal_runs
BEGIN SELECT RAISE(ABORT, 'signal_runs is append-only'); END;
CREATE TRIGGER signals_no_update BEFORE UPDATE ON signals
BEGIN SELECT RAISE(ABORT, 'signals is append-only'); END;
CREATE TRIGGER signals_no_delete BEFORE DELETE ON signals
BEGIN SELECT RAISE(ABORT, 'signals is append-only'); END;

CREATE VIEW signal_table AS
SELECT r.as_of, r.instrument, r.kind, s.horizon, s.score, s.conviction, r.event_risk, r.regime,
       r.valid_until, r.mode, r.schema_version, r.model_id, r.prompt_version, r.run_id,
       r.created_at
FROM signals s JOIN signal_runs r ON r.run_id = s.run_id;
"""


@dataclass(frozen=True)
class HorizonSignal:
    horizon: str
    score: float
    conviction: float


@dataclass(frozen=True)
class SignalRun:
    """Everything one decision produced. ``as_of`` is the information cutoff."""

    as_of: datetime
    instrument: str
    kind: str
    mode: str
    model_id: str
    prompt_version: str
    valid_until: datetime
    signals: Sequence[HorizonSignal]
    max_input_seen_at: datetime | None = None
    regime: str | None = None
    event_risk: float | None = None
    novelty: float | None = None
    attention_z: float | None = None
    dispersion: float | None = None
    rationale: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        identity = "|".join(
            (
                self.instrument, to_iso(self.as_of), self.kind, self.mode, self.model_id,
                self.prompt_version,
            )
        )
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]


@dataclass(frozen=True)
class SignalRow:
    """One row of the ``signal_table`` view."""

    as_of: datetime
    instrument: str
    kind: str
    horizon: str
    score: float
    conviction: float
    event_risk: float | None
    regime: str | None
    valid_until: datetime
    mode: str
    schema_version: int
    model_id: str
    prompt_version: str
    run_id: str
    created_at: datetime

    def is_stale(self, now: datetime) -> bool:
        return now > self.valid_until


class SignalStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), timeout=30, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def _init_schema(self) -> None:
        has_meta = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'"
        ).fetchone()
        if not has_meta:
            self._conn.executescript(_SCHEMA)
            self._conn.execute(
                "INSERT INTO meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            return
        row = self._conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        found = int(row["value"]) if row else None
        if found != SCHEMA_VERSION:
            raise RuntimeError(
                f"{self.path}: schema version {found}, this code expects {SCHEMA_VERSION}"
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SignalStore:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[None]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        else:
            self._conn.execute("COMMIT")

    # ------------------------------------------------------------------ write

    def write_run(self, run: SignalRun, *, now: datetime | None = None) -> str:
        """Validate and freeze one run. Returns its ``run_id``.

        The checks are the time discipline of the plan, enforced where signals are born:
        no input newer than the decision time, and no row that calls itself live unless
        it is written right after its decision time.
        """
        now = now or utc_now()
        _validate(run, now)
        run_id = run.run_id
        with self._tx():
            self._conn.execute(
                """
                INSERT INTO signal_runs (
                    run_id, as_of, instrument, kind, mode, schema_version, model_id,
                    prompt_version, valid_until, max_input_seen_at, regime, event_risk, novelty,
                    attention_z, dispersion, rationale, extra_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id, to_iso(run.as_of), run.instrument, run.kind, run.mode,
                    SCHEMA_VERSION,
                    run.model_id, run.prompt_version, to_iso(run.valid_until),
                    opt_iso(run.max_input_seen_at), run.regime, run.event_risk, run.novelty,
                    run.attention_z, run.dispersion, run.rationale,
                    json.dumps(run.extra, ensure_ascii=False, sort_keys=True)
                    if run.extra else None,
                    to_iso(now),
                ),
            )
            self._conn.executemany(
                "INSERT INTO signals (run_id, horizon, score, conviction) VALUES (?, ?, ?, ?)",
                [(run_id, s.horizon, float(s.score), float(s.conviction)) for s in run.signals],
            )
        return run_id

    # ------------------------------------------------------------------- read

    def rows(
        self,
        *,
        instrument: str | None = None,
        mode: str | None = None,
        kind: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        model_id: str | None = None,
        prompt_version: str | None = None,
    ) -> list[SignalRow]:
        """Rows of the contract view, ordered by decision time."""
        clauses, params = [], []
        if instrument is not None:
            clauses.append("instrument = ?")
            params.append(instrument)
        if mode is not None:
            clauses.append("mode = ?")
            params.append(mode)
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if model_id is not None:
            clauses.append("model_id = ?")
            params.append(model_id)
        if prompt_version is not None:
            clauses.append("prompt_version = ?")
            params.append(prompt_version)
        if start is not None:
            clauses.append("as_of >= ?")
            params.append(to_iso(start))
        if end is not None:
            clauses.append("as_of <= ?")
            params.append(to_iso(end))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        found = self._conn.execute(
            f"SELECT * FROM signal_table {where} ORDER BY as_of, instrument, run_id, horizon",
            params,
        ).fetchall()
        return [_to_row(row) for row in found]

    def has_run(self, instrument: str, kind: str, as_of: datetime, mode: str) -> bool:
        """Whether a run for this decision is already frozen (re-runs must not write twice)."""
        row = self._conn.execute(
            """SELECT 1 FROM signal_runs WHERE instrument = ? AND kind = ? AND as_of = ? AND mode = ?
               LIMIT 1""",
            (instrument, kind, to_iso(as_of), mode),
        ).fetchone()
        return row is not None

    def latest_live(
        self, instrument: str, now: datetime | None = None, *, kind: str | None = None
    ) -> list[SignalRow]:
        """The newest live run for an instrument (and kind), one row per horizon.

        Rows written after ``now`` are ignored. Callers must still check
        :meth:`SignalRow.is_stale`: a stale signal means the pipeline has stopped.
        """
        now = now or utc_now()
        head = self._conn.execute(
            """
            SELECT run_id FROM signal_runs
            WHERE instrument = ? AND mode = 'live' AND created_at <= ?
              AND (? IS NULL OR kind = ?)
            ORDER BY as_of DESC, created_at DESC LIMIT 1
            """,
            (instrument, to_iso(now), kind, kind),
        ).fetchone()
        if head is None:
            return []
        found = self._conn.execute(
            "SELECT * FROM signal_table WHERE run_id = ? ORDER BY horizon", (head["run_id"],)
        ).fetchall()
        return [_to_row(row) for row in found]

    def export_csv(
        self, path: str | Path, *, mode: str | None = "live", instrument: str | None = None
    ) -> int:
        """Write the contract view to a CSV file, replacing it atomically."""
        rows = self.rows(instrument=instrument, mode=mode)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(target.name + ".tmp")
        with temp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(EXPORT_COLUMNS)
            for row in rows:
                writer.writerow(
                    [
                        to_iso(row.as_of), row.instrument, row.kind, row.horizon,
                        repr(row.score),
                        repr(row.conviction),
                        "" if row.event_risk is None else repr(row.event_risk),
                        row.regime or "", to_iso(row.valid_until), row.mode,
                        row.schema_version, row.model_id, row.prompt_version, row.run_id,
                        to_iso(row.created_at),
                    ]
                )
        _replace_with_retry(temp, target)
        return len(rows)


def _validate(run: SignalRun, now: datetime) -> None:
    if run.mode not in MODES:
        raise ValueError(f"unknown mode {run.mode!r}")
    if run.kind not in KINDS:
        raise ValueError(f"unknown kind {run.kind!r}")
    if not run.instrument or not run.model_id or not run.prompt_version:
        raise ValueError("instrument, model_id and prompt_version are required")
    if not run.signals:
        raise ValueError("a run needs at least one horizon")
    horizons = [s.horizon for s in run.signals]
    if len(set(horizons)) != len(horizons):
        raise ValueError(f"duplicate horizons: {horizons}")
    for signal in run.signals:
        if signal.horizon not in HORIZONS:
            raise ValueError(f"unknown horizon {signal.horizon!r}")
        _check_range("score", signal.score, -1.0, 1.0)
        _check_range("conviction", signal.conviction, 0.0, 1.0)
    for name in ("event_risk", "novelty", "dispersion"):
        value = getattr(run, name)
        if value is not None:
            _check_range(name, value, 0.0, 1.0)
    if run.attention_z is not None and not math.isfinite(run.attention_z):
        raise ValueError("attention_z must be finite")
    if run.valid_until <= run.as_of:
        raise ValueError("valid_until must be after as_of")
    if run.max_input_seen_at is not None and run.max_input_seen_at > run.as_of:
        raise ValueError(
            "look-ahead: an input was first seen at "
            f"{to_iso(run.max_input_seen_at)}, after the decision time {to_iso(run.as_of)}"
        )
    if run.mode == "live":
        if run.as_of > now:
            raise ValueError("a live run cannot be dated in the future")
        if now - run.as_of > MAX_LIVE_LAG:
            raise ValueError(
                f"written {now - run.as_of} after its decision time: "
                "that is a replay, not a live run"
            )


def _check_range(name: str, value: float, low: float, high: float) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if not low <= value <= high:
        raise ValueError(f"{name} = {value} is outside [{low}, {high}]")


def _to_row(row: sqlite3.Row) -> SignalRow:
    return SignalRow(
        as_of=from_iso(row["as_of"]),
        instrument=row["instrument"],
        kind=row["kind"],
        horizon=row["horizon"],
        score=row["score"],
        conviction=row["conviction"],
        event_risk=row["event_risk"],
        regime=row["regime"],
        valid_until=from_iso(row["valid_until"]),
        mode=row["mode"],
        schema_version=row["schema_version"],
        model_id=row["model_id"],
        prompt_version=row["prompt_version"],
        run_id=row["run_id"],
        created_at=from_iso(row["created_at"]),
    )


def _replace_with_retry(temp: Path, target: Path, attempts: int = 10) -> None:
    """``os.replace`` fails on Windows while a reader holds the target open: retry briefly."""
    for attempt in range(attempts):
        try:
            os.replace(temp, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.2)
