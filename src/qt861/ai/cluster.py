"""Step 2: merge reports of the same happening into events (code only, deterministic).

Several outlets reporting one Fed decision become one event; the number of distinct
sources is its attention, and whether a similar event was seen recently is its novelty.
Events are built incrementally in the order items became visible, and every member keeps
its own visibility time, so a decision at time T can rebuild the event exactly as it
looked at T (:func:`event_as_of`), even if more reports arrived later.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from ..clock import from_iso, to_iso
from ..store.research_db import ResearchStore

JOIN_WINDOW = timedelta(hours=48)
OPEN_WINDOW = timedelta(hours=72)
NOVELTY_LOOKBACK = timedelta(days=14)
MATCH_THRESHOLD = 0.5
_STOP = {"the", "a", "of", "and", "to", "in", "on", "for", "btc", "bitcoin", "crypto", "news", "update"}
NOVELTY_HINT = {"new": 1.0, "follow_up": 0.5, "recap": 0.2}


def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", (text or "").lower()) if t and t not in _STOP}


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


@dataclass
class Member:
    id: int
    at: str
    src: str
    cat: str
    dir: float
    strength: float
    cred: float
    hz: str
    claim: str
    key: str
    ents: list[str]
    summary: str
    novelty: str = "new"
    #: ``source_id/item_key``: an edited article replaces its earlier version in the event.
    ik: str = ""

    def to_json(self) -> dict:
        return self.__dict__.copy()

    @classmethod
    def from_json(cls, raw: dict) -> Member:
        return cls(**{k: raw.get(k) for k in cls.__dataclass_fields__})


@dataclass
class Event:
    event_id: str
    instrument: str
    event_type: str
    members: list[Member] = field(default_factory=list)
    thread_key: str | None = None
    novelty: float = 1.0

    @property
    def key_tokens(self) -> set[str]:
        out: set[str] = set()
        for m in self.members:
            out |= _tokens(m.key)
        return out

    @property
    def entities(self) -> set[str]:
        return {e.lower() for m in self.members for e in m.ents}

    @property
    def last_at(self) -> datetime:
        return max(from_iso(m.at) for m in self.members)

    @property
    def first_at(self) -> datetime:
        return min(from_iso(m.at) for m in self.members)

    def current(self) -> list[Member]:
        """One member per article: the newest version of each."""
        latest: dict[str, Member] = {}
        for m in sorted(self.members, key=lambda m: (m.at, m.id)):
            latest[m.ik or str(m.id)] = m
        return list(latest.values())

    def summary(self, source_weights: dict[str, float] | None = None) -> dict:
        """Aggregate fields, weighting each report by credibility and source type."""
        weights = source_weights or {}
        members = self.current()
        total = sum(m.cred * weights.get(m.cat, 0.7) for m in members) or 1.0
        direction = sum(m.dir * m.cred * weights.get(m.cat, 0.7) for m in members) / total
        credible = [m for m in members if m.cred >= 0.5] or members
        # The title comes from the most trustworthy strong report, weighted by source type,
        # so a post cannot put its own words on top of an official event.
        lead = max(members, key=lambda m: (m.cred * m.strength * weights.get(m.cat, 0.7), -m.id))
        return {
            "event_id": self.event_id,
            "instrument": self.instrument,
            "first_available_at": to_iso(self.first_at),
            "last_available_at": to_iso(self.last_at),
            "title": lead.summary or lead.key,
            "event_type": self.event_type,
            "n_items": len(members),
            "n_sources": len({m.src for m in members}),
            "direction": round(direction, 4),
            "strength": round(max(m.strength for m in credible), 4),
            "credibility": round(max(m.cred for m in members), 4),
            "horizon": lead.hz,
            "novelty": round(self.novelty, 4),
            "thread_key": self.thread_key,
            "member_ids": [m.id for m in members],
        }

    def to_row(self, now: datetime, source_weights: dict | None = None) -> dict:
        s = self.summary(source_weights)
        return {
            "event_id": self.event_id, "instrument": self.instrument,
            "first_available_at": s["first_available_at"], "last_available_at": s["last_available_at"],
            "title": s["title"][:500], "event_type": self.event_type, "n_items": s["n_items"],
            "n_sources": s["n_sources"], "direction": s["direction"], "strength": s["strength"],
            "novelty": s["novelty"], "thread_key": self.thread_key,
            "members_json": json.dumps({"novelty": self.novelty, "members": [m.to_json() for m in self.members]},
                                       ensure_ascii=False),
            "updated_at": to_iso(now),
        }

    @classmethod
    def from_row(cls, row: dict) -> Event:
        payload = row["members"] if "members" in row else json.loads(row["members_json"])
        return cls(
            event_id=row["event_id"], instrument=row["instrument"], event_type=row.get("event_type") or "other",
            members=[Member.from_json(m) for m in payload["members"]], thread_key=row.get("thread_key"),
            novelty=float(payload.get("novelty", row.get("novelty") or 1.0)),
        )


def event_as_of(event: Event, as_of: datetime) -> Event | None:
    """The event as it looked at ``as_of``: only the reports visible by then."""
    members = [m for m in event.members if from_iso(m.at) <= as_of]
    if not members:
        return None
    return Event(event.event_id, event.instrument, event.event_type, members, event.thread_key, event.novelty)


def member_from_extraction(row: dict, category: str) -> Member:
    return Member(
        id=int(row["item_version_id"]), at=row["available_at"], src=row["source_id"], cat=category,
        dir=float(row.get("direction") or 0), strength=float(row.get("strength") or 0),
        cred=0.5 if row.get("credibility") is None else float(row["credibility"]), hz=row.get("horizon") or "days",
        claim=row.get("claim_type") or "opinion", key=_event_key(row), ents=list(row.get("entities") or []),
        summary=row.get("summary") or "", novelty=_novelty_hint(row),
        ik=f"{row['source_id']}/{row.get('item_key', '')}",
    )


def _event_key(row: dict) -> str:
    try:
        return str(json.loads(row.get("raw_json") or "{}").get("event_key") or "")
    except json.JSONDecodeError:
        return ""


def _novelty_hint(row: dict) -> str:
    try:
        return str(json.loads(row.get("raw_json") or "{}").get("novelty_hint") or "new")
    except json.JSONDecodeError:
        return "new"


def match_score(event: Event, member: Member, event_type: str) -> float:
    ents = _jaccard(event.entities, {e.lower() for e in member.ents})
    if member.cat != "official" and any(m.cat == "official" for m in event.members):
        # The event_key is the model's reading of untrusted text: joining an official
        # event takes the same event type and shared entities as well.
        if event.event_type != event_type or ents == 0.0:
            return 0.0
    if member.key and any(m.key == member.key for m in event.members):
        return 1.0
    key = _jaccard(event.key_tokens, _tokens(member.key))
    return 0.55 * key + 0.30 * ents + (0.15 if event.event_type == event_type else 0.0)


class Clusterer:
    def __init__(self, research: ResearchStore, run_label: str, *, source_weights: dict | None = None) -> None:
        self.research = research
        self.run_label = run_label
        self.source_weights = source_weights or {}

    def _cursor(self, instrument: str) -> str:
        return f"cluster:{self.run_label}:{instrument}"

    def add(self, instrument: str, rows: Sequence[dict], categories: dict[str, str], now: datetime) -> list[Event]:
        """Add newly visible relevant extractions (sorted by visibility); returns touched events."""
        rows = sorted(rows, key=lambda r: (r["available_at"], r["item_version_id"]))
        if not rows:
            return []
        first = from_iso(rows[0]["available_at"])
        last = from_iso(rows[-1]["available_at"])
        open_events = [Event.from_row(r) for r in self.research.events_between(
            self.run_label, instrument, first - OPEN_WINDOW, last)]
        recent_keys = self._recent_keys(instrument, first)
        touched: dict[str, Event] = {}
        for row in rows:
            member = member_from_extraction(row, categories.get(row["source_id"], "media"))
            at = from_iso(member.at)
            best, best_score = None, 0.0
            for event in open_events:
                if any(m.id == member.id for m in event.members):
                    best, best_score = event, 3.0  # already in this event
                    break
                if member.ik and any(m.ik == member.ik for m in event.members):
                    event.members.append(member)  # a newer version of the same article
                    best, best_score = event, 3.0
                    break
                if at - event.last_at > JOIN_WINDOW or event.first_at > at:
                    continue
                score = match_score(event, member, row.get("event_type") or "other")
                if score > best_score:
                    best, best_score = event, score
            if best is not None and best_score >= MATCH_THRESHOLD:
                if best_score < 3.0:
                    best.members.append(member)
                touched[best.event_id] = best
                continue
            event_id = "e" + hashlib.sha256(f"{self.run_label}|{instrument}|{member.id}".encode()).hexdigest()[:12]
            novelty = NOVELTY_HINT.get(member.novelty, 1.0)
            if _tokens(member.key) and any(_jaccard(_tokens(member.key), keys) >= 0.6 for keys in recent_keys):
                novelty = min(novelty, 0.3)  # the same story was already covered recently
            event = Event(event_id, instrument, row.get("event_type") or "other", [member], novelty=novelty)
            open_events.append(event)
            touched[event_id] = event
            recent_keys.append(_tokens(member.key))
        with self.research.tx():
            for event in touched.values():
                self.research.upsert_event(self.run_label, event.to_row(now, self.source_weights))
        return list(touched.values())

    def _recent_keys(self, instrument: str, before: datetime) -> list[set[str]]:
        rows = self.research.events_between(self.run_label, instrument, before - NOVELTY_LOOKBACK, before)
        keys = []
        for row in rows:
            event = Event.from_row(row)
            keys.append(event.key_tokens)
        return keys

    def events_as_of(self, instrument: str, start: datetime, as_of: datetime) -> list[Event]:
        """Events with a report visible in ``(start, as_of]``, each cut back to ``as_of``."""
        out = []
        for row in self.research.events_between(self.run_label, instrument, start, as_of):
            event = event_as_of(Event.from_row(row), as_of)
            if event is not None and event.last_at > start:
                out.append(event)
        return out


def importance(summary: dict) -> float:
    """Ranking used to pick the events a synthesis sees when there are too many."""
    return (abs(summary["direction"]) + 0.2) * summary["strength"] * summary["credibility"] * \
        (1 + math.log1p(summary["n_sources"])) * (0.5 + summary["novelty"])
