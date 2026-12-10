"""SQLite store for everything the AI pipeline derives from the raw archive.

Shared across runs:

* ``llm_calls``    every model call: model actually served, tokens, cost, output (audit);
* ``extractions``  per-item structured reading, keyed by item version, model and prompt
  version, so a replay with the same model and prompt reuses the work.

Namespaced by ``run_label`` (``live`` for the live pipeline, a name per replay):

* ``events``          clusters of items about the same happening (a derived cache);
* ``thread_versions`` every version of every narrative thread;
* ``state_versions``  every version of the global market-understanding document;
* ``synth_runs``      each synthesis: its exact inputs and outputs.

Rows in the audit tables are frozen (triggers reject UPDATE and DELETE).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from ..clock import from_iso, to_iso

SCHEMA_VERSION = 1

_APPEND_ONLY = ("llm_calls", "extractions", "thread_versions", "state_versions", "synth_runs")

_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE llm_calls (
    call_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at     TEXT NOT NULL,
    run_label      TEXT NOT NULL,
    purpose        TEXT NOT NULL,
    model          TEXT NOT NULL,
    served_model   TEXT,
    prompt_version TEXT NOT NULL,
    request_hash   TEXT NOT NULL,
    input_tokens   INTEGER,
    output_tokens  INTEGER,
    cache_read_tokens  INTEGER,
    cache_write_tokens INTEGER,
    cost_usd       REAL,
    stop_reason    TEXT,
    latency_ms     INTEGER,
    ok             INTEGER NOT NULL,
    error          TEXT,
    request_id     TEXT,
    batch          INTEGER NOT NULL DEFAULT 0,
    output_text    TEXT
);
CREATE INDEX idx_llm_calls_time ON llm_calls(created_at);

CREATE TABLE extractions (
    item_version_id INTEGER NOT NULL,
    model           TEXT NOT NULL,
    prompt_version  TEXT NOT NULL,
    source_id       TEXT NOT NULL,
    item_key        TEXT NOT NULL,
    available_at    TEXT,
    created_at      TEXT NOT NULL,
    relevant        INTEGER NOT NULL,
    instruments     TEXT NOT NULL,
    event_type      TEXT,
    direction       REAL,
    strength        REAL,
    horizon         TEXT,
    claim_type      TEXT,
    credibility     REAL,
    summary         TEXT,
    entities        TEXT,
    thread_hints    TEXT,
    raw_json        TEXT NOT NULL,
    PRIMARY KEY (item_version_id, model, prompt_version)
);
CREATE INDEX idx_extractions_avail ON extractions(model, prompt_version, available_at);

CREATE TABLE events (
    run_label          TEXT NOT NULL,
    event_id           TEXT NOT NULL,
    instrument         TEXT NOT NULL,
    first_available_at TEXT NOT NULL,
    last_available_at  TEXT NOT NULL,
    title              TEXT NOT NULL,
    event_type         TEXT,
    n_items            INTEGER NOT NULL,
    n_sources          INTEGER NOT NULL,
    direction          REAL,
    strength           REAL,
    novelty            REAL,
    thread_key         TEXT,
    members_json       TEXT NOT NULL,
    updated_at         TEXT NOT NULL,
    PRIMARY KEY (run_label, event_id)
);
CREATE INDEX idx_events_time ON events(run_label, instrument, last_available_at);

CREATE TABLE thread_versions (
    run_label      TEXT NOT NULL,
    thread_key     TEXT NOT NULL,
    version        INTEGER NOT NULL,
    as_of          TEXT NOT NULL,
    scope          TEXT NOT NULL,
    title          TEXT NOT NULL,
    status         TEXT NOT NULL,
    summary        TEXT NOT NULL,
    stance         REAL NOT NULL,
    weight         REAL NOT NULL,
    heat           REAL NOT NULL,
    timeline_json  TEXT NOT NULL,
    catalysts_json TEXT NOT NULL,
    changed_by     TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    PRIMARY KEY (run_label, thread_key, version)
);

CREATE TABLE state_versions (
    run_label      TEXT NOT NULL,
    instrument     TEXT NOT NULL,
    version        INTEGER NOT NULL,
    as_of          TEXT NOT NULL,
    state_json     TEXT NOT NULL,
    changelog_json TEXT NOT NULL,
    changed_by     TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    PRIMARY KEY (run_label, instrument, version)
);

CREATE TABLE synth_runs (
    run_id         TEXT PRIMARY KEY,
    run_label      TEXT NOT NULL,
    instrument     TEXT NOT NULL,
    kind           TEXT NOT NULL,
    as_of          TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    model          TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    status         TEXT NOT NULL,
    error          TEXT,
    signal_run_id  TEXT,
    input_json     TEXT NOT NULL,
    output_json    TEXT
);
CREATE INDEX idx_synth_runs_time ON synth_runs(run_label, instrument, kind, as_of);

CREATE TABLE cursors (
    name       TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- Live extraction failures per item version: after a few, the item is given up on so
-- that one bad item never stops the queue.
CREATE TABLE extract_failures (
    item_version_id INTEGER NOT NULL,
    model           TEXT NOT NULL,
    prompt_version  TEXT NOT NULL,
    attempts        INTEGER NOT NULL,
    last_error      TEXT,
    updated_at      TEXT NOT NULL,
    PRIMARY KEY (item_version_id, model, prompt_version)
);

-- The full text of every prompt version a model call used (the plan keeps them all).
CREATE TABLE prompts (
    prompt_version TEXT PRIMARY KEY,
    text           TEXT NOT NULL,
    first_used_at  TEXT NOT NULL
);
""" + "\n".join(
    f"""
CREATE TRIGGER {table}_no_update BEFORE UPDATE ON {table}
BEGIN SELECT RAISE(ABORT, '{table} is append-only'); END;
CREATE TRIGGER {table}_no_delete BEFORE DELETE ON {table}
BEGIN SELECT RAISE(ABORT, '{table} is append-only'); END;"""
    for table in _APPEND_ONLY
)


@dataclass(frozen=True)
class ThreadVersion:
    thread_key: str
    version: int
    as_of: datetime
    scope: str
    title: str
    status: str
    summary: str
    stance: float
    weight: float
    heat: float
    timeline: list
    catalysts: list
    changed_by: str


@dataclass(frozen=True)
class StateVersion:
    instrument: str
    version: int
    as_of: datetime
    state: dict
    changelog: list
    changed_by: str


class ResearchStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        # Model calls run in worker threads and log from there: one connection, one lock.
        self._conn = sqlite3.connect(str(path), timeout=30, isolation_level=None,
                                     check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self) -> None:
        has_meta = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'"
        ).fetchone()
        if not has_meta:
            self._conn.executescript(_SCHEMA)
            self._conn.execute(
                "INSERT INTO meta (key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),)
            )
            return
        row = self._conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if row is None or int(row["value"]) != SCHEMA_VERSION:
            raise RuntimeError(f"{self.path}: unexpected schema version")

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ResearchStore:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @contextmanager
    def tx(self) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    # ---------------------------------------------------------------- llm calls

    def log_call(self, **fields: Any) -> int:
        fields.setdefault("batch", 0)
        columns = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        with self._lock:
            cursor = self._conn.execute(
                f"INSERT INTO llm_calls ({columns}) VALUES ({marks})", tuple(fields.values())
            )
            return int(cursor.lastrowid)

    def spend(self, since: datetime | None = None, run_label: str | None = None) -> dict:
        """Cost by purpose and model. Failed calls count too: they were billed all the same."""
        clauses, params = ["1 = 1"], []
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(to_iso(since))
        if run_label is not None:
            clauses.append("run_label = ?")
            params.append(run_label)
        rows = self._conn.execute(
            f"""SELECT purpose, model, COUNT(*) AS n, SUM(ok) AS n_ok, SUM(input_tokens) AS inp,
                       SUM(output_tokens) AS outp, COALESCE(SUM(cost_usd), 0) AS cost
                FROM llm_calls WHERE {' AND '.join(clauses)} GROUP BY purpose, model""",
            params,
        ).fetchall()
        return {f"{r['purpose']}:{r['model']}": dict(r) for r in rows}

    # -------------------------------------------------------------- extractions

    def save_extraction(self, row: dict) -> None:
        with self._lock:
            self._save_extraction(row)

    def _save_extraction(self, row: dict) -> None:
        self._conn.execute(
            """INSERT OR IGNORE INTO extractions (
                   item_version_id, model, prompt_version, source_id, item_key, available_at,
                   created_at, relevant, instruments, event_type, direction, strength, horizon,
                   claim_type, credibility, summary, entities, thread_hints, raw_json
               ) VALUES (:item_version_id, :model, :prompt_version, :source_id, :item_key,
                   :available_at, :created_at, :relevant, :instruments, :event_type, :direction,
                   :strength, :horizon, :claim_type, :credibility, :summary, :entities,
                   :thread_hints, :raw_json)""",
            row,
        )

    def extracted_ids(self, ids: Sequence[int], model: str, prompt_version: str) -> set[int]:
        if not ids:
            return set()
        found: set[int] = set()
        for start in range(0, len(ids), 500):
            chunk = list(ids[start : start + 500])
            marks = ", ".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"""SELECT item_version_id FROM extractions
                    WHERE model = ? AND prompt_version = ? AND item_version_id IN ({marks})""",
                [model, prompt_version, *chunk],
            ).fetchall()
            found.update(int(r["item_version_id"]) for r in rows)
        return found

    def extractions_for(
        self, ids: Sequence[int], model: str, prompt_version: str
    ) -> dict[int, dict]:
        out: dict[int, dict] = {}
        for start in range(0, len(ids), 500):
            chunk = list(ids[start : start + 500])
            if not chunk:
                continue
            marks = ", ".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"""SELECT * FROM extractions WHERE model = ? AND prompt_version = ?
                    AND item_version_id IN ({marks})""",
                [model, prompt_version, *chunk],
            ).fetchall()
            for row in rows:
                record = dict(row)
                for key in ("instruments", "entities", "thread_hints"):
                    record[key] = json.loads(record[key]) if record[key] else []
                out[int(row["item_version_id"])] = record
        return out

    # ------------------------------------------------------------------- events

    def upsert_event(self, run_label: str, event: dict) -> None:
        self._conn.execute(
            """INSERT INTO events (run_label, event_id, instrument, first_available_at,
                   last_available_at, title, event_type, n_items, n_sources, direction,
                   strength, novelty, thread_key, members_json, updated_at)
               VALUES (:run_label, :event_id, :instrument, :first_available_at,
                   :last_available_at, :title, :event_type, :n_items, :n_sources, :direction,
                   :strength, :novelty, :thread_key, :members_json, :updated_at)
               ON CONFLICT(run_label, event_id) DO UPDATE SET
                   last_available_at = excluded.last_available_at, title = excluded.title,
                   event_type = excluded.event_type, n_items = excluded.n_items,
                   n_sources = excluded.n_sources, direction = excluded.direction,
                   strength = excluded.strength, novelty = excluded.novelty,
                   thread_key = COALESCE(excluded.thread_key, events.thread_key),
                   members_json = excluded.members_json, updated_at = excluded.updated_at""",
            {"run_label": run_label, **event},
        )

    def set_event_thread(self, run_label: str, event_id: str, thread_key: str) -> None:
        self._conn.execute(
            "UPDATE events SET thread_key = ? WHERE run_label = ? AND event_id = ?",
            (thread_key, run_label, event_id),
        )

    def events_between(
        self, run_label: str, instrument: str, start: datetime, end: datetime
    ) -> list[dict]:
        """Events with any member visible in ``(start, end]``."""
        rows = self._conn.execute(
            """SELECT * FROM events WHERE run_label = ? AND instrument = ?
               AND last_available_at > ? AND first_available_at <= ?
               ORDER BY first_available_at""",
            (run_label, instrument, to_iso(start), to_iso(end)),
        ).fetchall()
        out = []
        for row in rows:
            record = dict(row)
            record["members"] = json.loads(record.pop("members_json"))
            out.append(record)
        return out

    # ------------------------------------------------------------------ threads

    def save_thread(self, run_label: str, thread: ThreadVersion, created_at: datetime) -> ThreadVersion:
        """Store a new version; its number is assigned here (the highest so far plus one).

        A replay that re-runs an earlier decision writes a version dated before newer
        ones; reads order by date first, so each decision still sees the right one.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT MAX(version) AS v FROM thread_versions WHERE run_label = ? AND thread_key = ?",
                (run_label, thread.thread_key),
            ).fetchone()
            thread = replace(thread, version=int(row["v"] or 0) + 1)
            self._insert_thread(run_label, thread, created_at)
        return thread

    def _insert_thread(self, run_label: str, thread: ThreadVersion, created_at: datetime) -> None:
        self._conn.execute(
            """INSERT INTO thread_versions (run_label, thread_key, version, as_of, scope, title,
                   status, summary, stance, weight, heat, timeline_json, catalysts_json,
                   changed_by, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run_label, thread.thread_key, thread.version, to_iso(thread.as_of), thread.scope,
                thread.title, thread.status, thread.summary, float(thread.stance),
                float(thread.weight), float(thread.heat),
                json.dumps(thread.timeline, ensure_ascii=False),
                json.dumps(thread.catalysts, ensure_ascii=False), thread.changed_by,
                to_iso(created_at),
            ),
        )

    def threads_as_of(self, run_label: str, as_of: datetime) -> dict[str, ThreadVersion]:
        """Newest version of every thread written at or before ``as_of``."""
        rows = self._conn.execute(
            """SELECT * FROM (
                   SELECT t.*, ROW_NUMBER() OVER (
                       PARTITION BY thread_key ORDER BY as_of DESC, version DESC) AS rn
                   FROM thread_versions t WHERE run_label = ? AND as_of <= ?
               ) WHERE rn = 1 ORDER BY thread_key""",
            (run_label, to_iso(as_of)),
        ).fetchall()
        return {row["thread_key"]: _thread(row) for row in rows}

    def thread_started(self, run_label: str, thread_key: str) -> datetime | None:
        row = self._conn.execute(
            "SELECT MIN(as_of) AS t FROM thread_versions WHERE run_label = ? AND thread_key = ?",
            (run_label, thread_key),
        ).fetchone()
        return from_iso(row["t"]) if row and row["t"] else None

    # -------------------------------------------------------------------- state

    def save_state(
        self, run_label: str, version: StateVersion, created_at: datetime
    ) -> StateVersion:
        """Store a new version; its number is assigned here (see :meth:`save_thread`)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT MAX(version) AS v FROM state_versions WHERE run_label = ? AND instrument = ?",
                (run_label, version.instrument),
            ).fetchone()
            version = replace(version, version=int(row["v"] or 0) + 1)
            self._conn.execute(
                """INSERT INTO state_versions (run_label, instrument, version, as_of, state_json,
                       changelog_json, changed_by, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_label, version.instrument, version.version, to_iso(version.as_of),
                    json.dumps(version.state, ensure_ascii=False, sort_keys=True),
                    json.dumps(version.changelog, ensure_ascii=False), version.changed_by,
                    to_iso(created_at),
                ),
            )
        return version

    def state_as_of(self, run_label: str, instrument: str, as_of: datetime) -> StateVersion | None:
        row = self._conn.execute(
            """SELECT * FROM state_versions WHERE run_label = ? AND instrument = ? AND as_of <= ?
               ORDER BY as_of DESC, version DESC LIMIT 1""",
            (run_label, instrument, to_iso(as_of)),
        ).fetchone()
        if row is None:
            return None
        return StateVersion(
            instrument=row["instrument"], version=row["version"], as_of=from_iso(row["as_of"]),
            state=json.loads(row["state_json"]), changelog=json.loads(row["changelog_json"]),
            changed_by=row["changed_by"],
        )

    def state_history(self, run_label: str, instrument: str, start: datetime, end: datetime) -> list[StateVersion]:
        rows = self._conn.execute(
            """SELECT * FROM state_versions WHERE run_label = ? AND instrument = ?
               AND as_of > ? AND as_of <= ? ORDER BY as_of, version""",
            (run_label, instrument, to_iso(start), to_iso(end)),
        ).fetchall()
        return [
            StateVersion(r["instrument"], r["version"], from_iso(r["as_of"]),
                         json.loads(r["state_json"]), json.loads(r["changelog_json"]), r["changed_by"])
            for r in rows
        ]

    # --------------------------------------------------------------- synth runs

    def save_synth_run(self, record: dict) -> None:
        self._conn.execute(
            """INSERT INTO synth_runs (run_id, run_label, instrument, kind, as_of, created_at,
                   model, prompt_version, status, error, signal_run_id, input_json, output_json)
               VALUES (:run_id, :run_label, :instrument, :kind, :as_of, :created_at, :model,
                   :prompt_version, :status, :error, :signal_run_id, :input_json, :output_json)""",
            record,
        )

    def synth_runs(self, run_label: str, instrument: str, start: datetime, end: datetime, kind: str | None = None) -> list[dict]:
        rows = self._conn.execute(
            """SELECT * FROM synth_runs WHERE run_label = ? AND instrument = ? AND as_of > ?
               AND as_of <= ? AND (? IS NULL OR kind = ?) ORDER BY as_of""",
            (run_label, instrument, to_iso(start), to_iso(end), kind, kind),
        ).fetchall()
        return [dict(r) for r in rows]

    def synth_attempts(self, run_label: str, instrument: str, kind: str, as_of: datetime) -> int:
        row = self._conn.execute(
            """SELECT COUNT(*) AS n FROM synth_runs WHERE run_label = ? AND instrument = ? AND kind = ?
               AND as_of = ?""",
            (run_label, instrument, kind, to_iso(as_of)),
        ).fetchone()
        return int(row["n"]) if row else 0

    def last_synth(self, run_label: str, instrument: str, kind: str) -> dict | None:
        row = self._conn.execute(
            """SELECT * FROM synth_runs WHERE run_label = ? AND instrument = ? AND kind = ?
               AND status = 'ok' ORDER BY as_of DESC LIMIT 1""",
            (run_label, instrument, kind),
        ).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------- extraction support

    def note_extract_failure(self, item_version_id: int, model: str, prompt_version: str, error: str,
                             now: datetime) -> int:
        """Count one more failed attempt; returns the number of attempts so far."""
        with self._lock:
            self._conn.execute(
                """INSERT INTO extract_failures (item_version_id, model, prompt_version, attempts,
                       last_error, updated_at) VALUES (?, ?, ?, 1, ?, ?)
                   ON CONFLICT(item_version_id, model, prompt_version) DO UPDATE SET
                       attempts = attempts + 1, last_error = excluded.last_error,
                       updated_at = excluded.updated_at""",
                (item_version_id, model, prompt_version, error[:2000], to_iso(now)),
            )
            row = self._conn.execute(
                """SELECT attempts FROM extract_failures WHERE item_version_id = ? AND model = ?
                   AND prompt_version = ?""",
                (item_version_id, model, prompt_version),
            ).fetchone()
        return int(row["attempts"])

    def last_ok_call_at(self, purpose: str, model: str) -> datetime | None:
        row = self._conn.execute(
            "SELECT MAX(created_at) AS t FROM llm_calls WHERE purpose = ? AND model = ? AND ok = 1",
            (purpose, model),
        ).fetchone()
        return from_iso(row["t"]) if row["t"] else None

    def given_up_ids(self, ids: Sequence[int], model: str, prompt_version: str, max_attempts: int) -> set[int]:
        """Item versions whose extraction failed ``max_attempts`` times or more."""
        found: set[int] = set()
        for start in range(0, len(ids), 500):
            chunk = list(ids[start : start + 500])
            if not chunk:
                continue
            marks = ", ".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"""SELECT item_version_id FROM extract_failures
                    WHERE model = ? AND prompt_version = ? AND attempts >= ? AND item_version_id IN ({marks})""",
                [model, prompt_version, max_attempts, *chunk],
            ).fetchall()
            found.update(int(r["item_version_id"]) for r in rows)
        return found

    def extraction_ids_created_after(self, model: str, prompt_version: str, after: datetime,
                                     limit: int = 5000) -> list[int]:
        """Item versions whose extraction was stored after ``after`` (wall-clock time)."""
        rows = self._conn.execute(
            """SELECT item_version_id FROM extractions WHERE model = ? AND prompt_version = ?
               AND relevant = 1 AND created_at > ? ORDER BY created_at LIMIT ?""",
            (model, prompt_version, to_iso(after), limit),
        ).fetchall()
        return [int(r["item_version_id"]) for r in rows]

    def save_prompt(self, prompt_version: str, text: str, now: datetime) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO prompts (prompt_version, text, first_used_at) VALUES (?, ?, ?)",
                (prompt_version, text, to_iso(now)),
            )

    def prompt_text(self, prompt_version: str) -> str | None:
        row = self._conn.execute("SELECT text FROM prompts WHERE prompt_version = ?",
                                 (prompt_version,)).fetchone()
        return row["text"] if row else None

    # ------------------------------------------------------------------ cursors

    def get_cursor(self, name: str, default: str | None = None) -> str | None:
        row = self._conn.execute("SELECT value FROM cursors WHERE name = ?", (name,)).fetchone()
        return row["value"] if row else default

    def cursors_with_prefix(self, prefix: str) -> dict[str, str]:
        rows = self._conn.execute(
            "SELECT name, value FROM cursors WHERE substr(name, 1, ?) = ?", (len(prefix), prefix)
        ).fetchall()
        return {r["name"]: r["value"] for r in rows}

    def set_cursor(self, name: str, value: str, now: datetime) -> None:
        self._conn.execute(
            """INSERT INTO cursors (name, value, updated_at) VALUES (?, ?, ?)
               ON CONFLICT(name) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at""",
            (name, value, to_iso(now)),
        )


def _thread(row: sqlite3.Row) -> ThreadVersion:
    return ThreadVersion(
        thread_key=row["thread_key"], version=row["version"], as_of=from_iso(row["as_of"]),
        scope=row["scope"], title=row["title"], status=row["status"], summary=row["summary"],
        stance=row["stance"], weight=row["weight"], heat=row["heat"],
        timeline=json.loads(row["timeline_json"]), catalysts=json.loads(row["catalysts_json"]),
        changed_by=row["changed_by"],
    )
