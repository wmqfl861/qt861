"""SQLite archive for news items: append-only and bitemporal.

Each stored row is one *version* of one item from one source and carries two clocks:

* ``published_at``: when the source says the item was published (may be missing or wrong);
* ``first_seen_at``: when this system first received that version.

Rows are never updated or deleted (triggers enforce it). An edited article becomes a new
version with its own ``first_seen_at``, so a replay can read exactly what was visible at
any past instant with :meth:`NewsStore.items_as_of` and nothing that arrived later.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from ..clock import from_iso, opt_iso, to_iso
from ..textnorm import content_hash

SCHEMA_VERSION = 1

#: ``live``      first seen by a scheduled fetch: ``first_seen_at`` is when it became visible.
#: ``bootstrap`` first fetch of a source: ``first_seen_at`` is real but late for older items.
#: ``backfill``  imported history: visibility is estimated as ``published_at`` plus a delay.
INGEST_MODES = ("live", "bootstrap", "backfill")

_SCHEMA = """
CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE sources (
    source_id           TEXT PRIMARY KEY,
    kind                TEXT NOT NULL,
    name                TEXT NOT NULL,
    category            TEXT NOT NULL,
    url                 TEXT,
    lang                TEXT,
    first_registered_at TEXT NOT NULL
);

CREATE TABLE raw_items (
    item_version_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id       TEXT    NOT NULL REFERENCES sources(source_id),
    item_key        TEXT    NOT NULL,
    version_no      INTEGER NOT NULL,
    content_hash    TEXT    NOT NULL,
    url             TEXT,
    title           TEXT    NOT NULL,
    text            TEXT    NOT NULL,
    body_html       TEXT,
    author          TEXT,
    lang            TEXT,
    published_at    TEXT,
    updated_at      TEXT,
    first_seen_at   TEXT    NOT NULL,
    ingest_mode     TEXT    NOT NULL CHECK (ingest_mode IN ('live', 'bootstrap', 'backfill')),
    extra_json      TEXT,
    UNIQUE (source_id, item_key, version_no)
);
CREATE INDEX idx_raw_items_first_seen ON raw_items(first_seen_at);
CREATE INDEX idx_raw_items_published  ON raw_items(published_at);

CREATE TRIGGER raw_items_no_update BEFORE UPDATE ON raw_items
BEGIN SELECT RAISE(ABORT, 'raw_items is append-only'); END;
CREATE TRIGGER raw_items_no_delete BEFORE DELETE ON raw_items
BEGIN SELECT RAISE(ABORT, 'raw_items is append-only'); END;

CREATE TABLE fetch_log (
    fetch_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id    TEXT    NOT NULL,
    started_at   TEXT    NOT NULL,
    finished_at  TEXT    NOT NULL,
    ok           INTEGER NOT NULL,
    http_status  INTEGER,
    not_modified INTEGER NOT NULL DEFAULT 0,
    n_seen       INTEGER NOT NULL DEFAULT 0,
    n_new        INTEGER NOT NULL DEFAULT 0,
    n_changed    INTEGER NOT NULL DEFAULT 0,
    overflow     INTEGER NOT NULL DEFAULT 0,
    error        TEXT
);
CREATE INDEX idx_fetch_log_source_time ON fetch_log(source_id, started_at);

CREATE TABLE source_state (
    source_id     TEXT PRIMARY KEY,
    etag          TEXT,
    last_modified TEXT,
    cursor_json   TEXT,
    updated_at    TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class Item:
    """One item exactly as a collector saw it."""

    key: str
    title: str
    text: str = ""
    url: str | None = None
    body_html: str | None = None
    author: str | None = None
    lang: str | None = None
    published_at: datetime | None = None
    updated_at: datetime | None = None
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ItemVersion:
    """One stored version. ``available_at`` is filled in by point-in-time reads."""

    item_version_id: int
    source_id: str
    item_key: str
    version_no: int
    content_hash: str
    url: str | None
    title: str
    text: str
    body_html: str | None
    author: str | None
    lang: str | None
    published_at: datetime | None
    updated_at: datetime | None
    first_seen_at: datetime
    ingest_mode: str
    extra: dict
    available_at: datetime | None = None


@dataclass(frozen=True)
class IngestStats:
    n_seen: int = 0
    n_new: int = 0
    n_changed: int = 0
    n_unchanged: int = 0
    #: Entries repeated inside the same fetch (counted once).
    n_duplicate: int = 0

    @property
    def n_known(self) -> int:
        """Entries of this fetch that the archive held before the fetch (changed or not).

        Collectors decide from this whether their window rolled over (no overlap with what
        is stored means items may have been missed), so a repeat inside the same response
        must not count: it is not evidence of overlap with the archive.
        """
        return self.n_changed + self.n_unchanged


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    kind: str
    name: str
    category: str
    url: str | None = None
    lang: str | None = None


@dataclass(frozen=True)
class SourceState:
    etag: str | None = None
    last_modified: str | None = None
    #: Source-specific resume point, e.g. the newest X post id already archived.
    cursor: dict = field(default_factory=dict)


@dataclass(frozen=True)
class FetchHealth:
    """Fetch history of one source since a given instant."""

    source_id: str
    first_ok_at: datetime | None
    last_ok_at: datetime | None
    last_attempt_at: datetime | None
    last_error: str | None
    n_ok: int
    n_fail: int
    n_new: int
    n_changed: int
    n_overflow: int
    last_overflow_at: datetime | None
    max_gap_seconds: float | None


class NewsStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), timeout=30, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    # ------------------------------------------------------------------ setup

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

    def __enter__(self) -> NewsStore:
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

    # ---------------------------------------------------------------- sources

    def register_source(self, source: SourceRecord, now: datetime) -> None:
        """Create the source row, or refresh its descriptive fields."""
        self._conn.execute(
            """
            INSERT INTO sources (source_id, kind, name, category, url, lang, first_registered_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id) DO UPDATE SET
                kind = excluded.kind, name = excluded.name, category = excluded.category,
                url = excluded.url, lang = excluded.lang
            """,
            (source.source_id, source.kind, source.name, source.category, source.url,
             source.lang, to_iso(now)),
        )

    def get_state(self, source_id: str) -> SourceState:
        row = self._conn.execute(
            "SELECT etag, last_modified, cursor_json FROM source_state WHERE source_id = ?",
            (source_id,),
        ).fetchone()
        if row is None:
            return SourceState()
        cursor = json.loads(row["cursor_json"]) if row["cursor_json"] else {}
        return SourceState(row["etag"], row["last_modified"], cursor)

    def set_state(self, source_id: str, state: SourceState, now: datetime) -> None:
        self._conn.execute(
            """
            INSERT INTO source_state (source_id, etag, last_modified, cursor_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(source_id) DO UPDATE SET
                etag = excluded.etag, last_modified = excluded.last_modified,
                cursor_json = excluded.cursor_json, updated_at = excluded.updated_at
            """,
            (
                source_id, state.etag, state.last_modified,
                json.dumps(state.cursor, sort_keys=True) if state.cursor else None,
                to_iso(now),
            ),
        )

    # ------------------------------------------------------------------ write

    def record_items(
        self,
        source_id: str,
        items: Sequence[Item],
        *,
        seen_at: datetime,
        ingest_mode: str,
    ) -> IngestStats:
        """Append what is new. An item whose text changed becomes a new version."""
        if ingest_mode not in INGEST_MODES:
            raise ValueError(f"unknown ingest_mode {ingest_mode!r}")
        seen = to_iso(seen_at)
        n_new = n_changed = n_unchanged = n_duplicate = 0
        in_this_fetch: set[str] = set()
        with self._tx():
            for item in items:
                if not item.key:
                    raise ValueError(f"{source_id}: item without a key: {item.title!r}")
                if item.key in in_this_fetch:
                    # The same entry twice in one response (a feed repeating a GUID, a new
                    # flash shifting a paged list): keep the first, never count it as known.
                    n_duplicate += 1
                    continue
                in_this_fetch.add(item.key)
                digest = content_hash(item.title, item.text)
                latest = self._conn.execute(
                    """
                    SELECT version_no, content_hash FROM raw_items
                    WHERE source_id = ? AND item_key = ?
                    ORDER BY version_no DESC LIMIT 1
                    """,
                    (source_id, item.key),
                ).fetchone()
                if latest is None:
                    version_no = 1
                    n_new += 1
                elif latest["content_hash"] == digest or ingest_mode == "backfill":
                    # A backfill never adds versions to an item the archive already holds:
                    # its estimated visibility could predate what was really seen live.
                    n_unchanged += 1
                    continue
                else:
                    version_no = latest["version_no"] + 1
                    n_changed += 1
                self._conn.execute(
                    """
                    INSERT INTO raw_items (
                        source_id, item_key, version_no, content_hash, url, title, text,
                        body_html, author, lang, published_at, updated_at, first_seen_at,
                        ingest_mode, extra_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        source_id, item.key, version_no, digest, item.url, item.title or "",
                        item.text or "", item.body_html, item.author, item.lang,
                        opt_iso(item.published_at), opt_iso(item.updated_at), seen, ingest_mode,
                        json.dumps(item.extra, ensure_ascii=False, sort_keys=True)
                        if item.extra else None,
                    ),
                )
        return IngestStats(len(items), n_new, n_changed, n_unchanged, n_duplicate)

    def log_fetch(
        self,
        source_id: str,
        *,
        started_at: datetime,
        finished_at: datetime,
        ok: bool,
        http_status: int | None = None,
        not_modified: bool = False,
        stats: IngestStats | None = None,
        overflow: bool = False,
        error: str | None = None,
    ) -> None:
        stats = stats or IngestStats()
        self._conn.execute(
            """
            INSERT INTO fetch_log (
                source_id, started_at, finished_at, ok, http_status, not_modified,
                n_seen, n_new, n_changed, overflow, error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source_id, to_iso(started_at), to_iso(finished_at), int(ok), http_status,
                int(not_modified), stats.n_seen, stats.n_new, stats.n_changed, int(overflow),
                (error or None) and error[:2000],
            ),
        )

    # ------------------------------------------------------------------- read

    def items_as_of(
        self,
        as_of: datetime,
        *,
        since: datetime | None = None,
        backfill_delay: timedelta = timedelta(minutes=15),
        source_ids: Sequence[str] | None = None,
    ) -> list[ItemVersion]:
        """Return, for each item, the newest version that was visible at ``as_of``.

        A live or bootstrap version is visible from its ``first_seen_at``. A backfilled
        version has no honest first-seen time, so it counts as visible ``backfill_delay``
        after its ``published_at``; without a ``published_at`` it is never visible.

        With ``since``, only items whose visible version appeared in ``(since, as_of]``
        are returned: the news that is new, or newly edited, in that window.
        """
        params: dict[str, object] = {
            "as_of": to_iso(as_of),
            "delay": f"+{backfill_delay.total_seconds():.3f} seconds",
        }
        filters = ["rn = 1"]
        candidates = ""
        if since is not None:
            params["since"] = to_iso(since)
            filters.append("available_at > :since")
            # Index-friendly prefilter: only items with some version that became visible
            # inside (since, as_of] can qualify. Ranking still sees all their versions.
            params["since_pub"] = to_iso(since - backfill_delay)
            params["as_of_pub"] = to_iso(as_of - backfill_delay)
            candidates = """
                WHERE (r.source_id, r.item_key) IN (
                    SELECT source_id, item_key FROM raw_items
                    WHERE ingest_mode != 'backfill'
                      AND first_seen_at > :since AND first_seen_at <= :as_of
                    UNION
                    SELECT source_id, item_key FROM raw_items
                    WHERE ingest_mode = 'backfill'
                      AND published_at > :since_pub AND published_at <= :as_of_pub
                )"""
        if source_ids is not None:
            if not source_ids:
                return []
            names = []
            for index, source_id in enumerate(source_ids):
                params[f"src{index}"] = source_id
                names.append(f":src{index}")
            filters.append(f"source_id IN ({', '.join(names)})")
        rows = self._conn.execute(
            f"""
            WITH visible AS (
                SELECT r.*,
                       CASE WHEN r.ingest_mode = 'backfill'
                            THEN strftime('%Y-%m-%dT%H:%M:%fZ', r.published_at, :delay)
                            ELSE r.first_seen_at
                       END AS available_at
                FROM raw_items r
                {candidates}
            ),
            ranked AS (
                SELECT v.*,
                       ROW_NUMBER() OVER (
                           PARTITION BY v.source_id, v.item_key ORDER BY v.version_no DESC
                       ) AS rn
                FROM visible v
                WHERE v.available_at IS NOT NULL AND v.available_at <= :as_of
            )
            SELECT * FROM ranked
            WHERE {' AND '.join(filters)}
            ORDER BY available_at, item_version_id
            """,
            params,
        ).fetchall()
        return [_row_to_version(row) for row in rows]

    def versions_in_window(
        self, start: datetime, end: datetime, *, backfill_delay: timedelta = timedelta(minutes=15)
    ) -> list[ItemVersion]:
        """Every stored version that became visible in ``(start, end]``, oldest first.

        Unlike :meth:`items_as_of`, an item edited later in the window keeps its earlier
        versions: each one is what the decisions between two edits saw. History
        extraction reads them all, as the live path does.
        """
        params = {
            "start": to_iso(start), "end": to_iso(end),
            "start_pub": to_iso(start - backfill_delay), "end_pub": to_iso(end - backfill_delay),
            "delay": f"+{backfill_delay.total_seconds():.3f} seconds",
        }
        rows = self._conn.execute(
            """
            SELECT r.*,
                   CASE WHEN r.ingest_mode = 'backfill'
                        THEN strftime('%Y-%m-%dT%H:%M:%fZ', r.published_at, :delay)
                        ELSE r.first_seen_at
                   END AS available_at
            FROM raw_items r
            WHERE (r.ingest_mode != 'backfill' AND r.first_seen_at > :start AND r.first_seen_at <= :end)
               OR (r.ingest_mode = 'backfill' AND r.published_at > :start_pub
                   AND r.published_at <= :end_pub)
            ORDER BY available_at, item_version_id
            """,
            params,
        ).fetchall()
        return [_row_to_version(row) for row in rows]

    def versions(self, source_id: str, item_key: str) -> list[ItemVersion]:
        """Every stored version of one item, oldest first."""
        rows = self._conn.execute(
            "SELECT * FROM raw_items WHERE source_id = ? AND item_key = ? ORDER BY version_no",
            (source_id, item_key),
        ).fetchall()
        return [_row_to_version(row) for row in rows]

    def count_items(self, source_id: str | None = None) -> int:
        """Number of distinct items (not versions)."""
        if source_id is None:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM raw_items WHERE version_no = 1"
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM raw_items WHERE version_no = 1 AND source_id = ?",
                (source_id,),
            ).fetchone()
        return int(row["n"])

    def get_version(self, item_version_id: int) -> ItemVersion | None:
        row = self._conn.execute(
            "SELECT * FROM raw_items WHERE item_version_id = ?", (item_version_id,)
        ).fetchone()
        return _row_to_version(row) if row else None

    def versions_after(self, item_version_id: int, limit: int = 1000) -> list[ItemVersion]:
        """Stored versions with an id above ``item_version_id``, in insertion order.

        The AI extraction step walks the archive with this, so every version (an edit too)
        is read exactly once per prompt version.
        """
        rows = self._conn.execute(
            "SELECT * FROM raw_items WHERE item_version_id > ? ORDER BY item_version_id LIMIT ?",
            (item_version_id, limit),
        ).fetchall()
        return [_row_to_version(row) for row in rows]

    def versions_by_ids(self, ids: Sequence[int]) -> list[ItemVersion]:
        """The given versions, in id order (unknown ids are skipped)."""
        out: list[ItemVersion] = []
        unique = sorted(set(int(i) for i in ids))
        for start in range(0, len(unique), 500):
            chunk = unique[start:start + 500]
            marks = ", ".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT * FROM raw_items WHERE item_version_id IN ({marks}) ORDER BY item_version_id", chunk
            ).fetchall()
            out.extend(_row_to_version(row) for row in rows)
        return out

    def first_version_id_seen_since(self, when: datetime) -> int:
        """The first version stored at or after ``when`` (one past the last if none)."""
        row = self._conn.execute(
            "SELECT MIN(item_version_id) AS m FROM raw_items WHERE first_seen_at >= ?", (to_iso(when),)
        ).fetchone()
        return int(row["m"]) if row["m"] is not None else self.max_version_id() + 1

    def max_version_id(self) -> int:
        row = self._conn.execute("SELECT MAX(item_version_id) AS m FROM raw_items").fetchone()
        return int(row["m"] or 0)

    def source_ids(self) -> list[str]:
        rows = self._conn.execute("SELECT source_id FROM sources ORDER BY source_id").fetchall()
        return [row["source_id"] for row in rows]

    def source_records(self) -> dict[str, SourceRecord]:
        rows = self._conn.execute("SELECT * FROM sources").fetchall()
        return {
            row["source_id"]: SourceRecord(
                row["source_id"], row["kind"], row["name"], row["category"], row["url"],
                row["lang"],
            )
            for row in rows
        }

    # ----------------------------------------------------------- fetch history

    def has_successful_fetch(self, source_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM fetch_log WHERE source_id = ? AND ok = 1 LIMIT 1", (source_id,)
        ).fetchone()
        return row is not None

    def last_attempt_at(self, source_id: str) -> datetime | None:
        row = self._conn.execute(
            "SELECT MAX(started_at) AS t FROM fetch_log WHERE source_id = ?", (source_id,)
        ).fetchone()
        return from_iso(row["t"]) if row and row["t"] else None

    def last_ok_at(self, source_id: str) -> datetime | None:
        row = self._conn.execute(
            "SELECT MAX(finished_at) AS t FROM fetch_log WHERE source_id = ? AND ok = 1",
            (source_id,),
        ).fetchone()
        return from_iso(row["t"]) if row and row["t"] else None

    def consecutive_failures(self, source_id: str, limit: int = 50) -> int:
        """How many of the most recent attempts failed in a row."""
        rows = self._conn.execute(
            "SELECT ok FROM fetch_log WHERE source_id = ? ORDER BY fetch_id DESC LIMIT ?",
            (source_id, limit),
        ).fetchall()
        count = 0
        for row in rows:
            if row["ok"]:
                break
            count += 1
        return count

    def fetch_health(self, source_id: str, since: datetime) -> FetchHealth:
        rows = self._conn.execute(
            """
            SELECT started_at, finished_at, ok, n_new, n_changed, overflow, error
            FROM fetch_log WHERE source_id = ? AND started_at >= ? ORDER BY fetch_id
            """,
            (source_id, to_iso(since)),
        ).fetchall()
        ok_times = [from_iso(row["finished_at"]) for row in rows if row["ok"]]
        overflow_times = [from_iso(row["finished_at"]) for row in rows if row["overflow"]]
        failures = [row for row in rows if not row["ok"]]
        max_gap = None
        if len(ok_times) >= 2:
            max_gap = max(
                (later - earlier).total_seconds()
                for earlier, later in zip(ok_times, ok_times[1:], strict=False)
            )
        first_ok_ever = self._conn.execute(
            "SELECT MIN(finished_at) AS t FROM fetch_log WHERE source_id = ? AND ok = 1",
            (source_id,),
        ).fetchone()
        return FetchHealth(
            source_id=source_id,
            first_ok_at=from_iso(first_ok_ever["t"]) if first_ok_ever["t"] else None,
            last_ok_at=ok_times[-1] if ok_times else self.last_ok_at(source_id),
            last_attempt_at=from_iso(rows[-1]["started_at"]) if rows else None,
            last_error=failures[-1]["error"] if failures and not rows[-1]["ok"] else None,
            n_ok=len(ok_times),
            n_fail=len(failures),
            n_new=sum(row["n_new"] for row in rows),
            n_changed=sum(row["n_changed"] for row in rows),
            n_overflow=len(overflow_times),
            last_overflow_at=overflow_times[-1] if overflow_times else None,
            max_gap_seconds=max_gap,
        )


def _row_to_version(row: sqlite3.Row) -> ItemVersion:
    keys = row.keys()
    available = row["available_at"] if "available_at" in keys else None
    return ItemVersion(
        item_version_id=row["item_version_id"],
        source_id=row["source_id"],
        item_key=row["item_key"],
        version_no=row["version_no"],
        content_hash=row["content_hash"],
        url=row["url"],
        title=row["title"],
        text=row["text"],
        body_html=row["body_html"],
        author=row["author"],
        lang=row["lang"],
        published_at=from_iso(row["published_at"]) if row["published_at"] else None,
        updated_at=from_iso(row["updated_at"]) if row["updated_at"] else None,
        first_seen_at=from_iso(row["first_seen_at"]),
        ingest_mode=row["ingest_mode"],
        extra=json.loads(row["extra_json"]) if row["extra_json"] else {},
        available_at=from_iso(available) if available else None,
    )
