"""Step 3: narrative threads, the middle layer of memory.

Each thread (rates path, ETF flows, ...) is stored as versions in ``thread_versions``; a
decision at T reads the newest version written at or before T. The model assigns new
events to threads and rewrites the threads they touch; heat (recent activity) and the
quiet-thread rules are computed in code.

Live runs start from the seed threads in the instrument file. Replays start empty, so
the pipeline discovers its own themes and no hindsight about what mattered leaks in.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from ..clock import from_iso, utc_now
from ..store.research_db import ResearchStore, ThreadVersion
from .cluster import Event
from .llm import LLMClient, LLMRequest, answer_tokens, clamp
from .prompts import load_prompt
from .schemas import THREAD_STATUS, threads_schema

logger = logging.getLogger(__name__)

KEY_RE = re.compile(r"^[a-z0-9_]{3,40}$")
#: Marks an event the model saw and left out as noise, so it is not sent again.
NO_THREAD = "none"
MAX_EVENTS = 60
TIMELINE_KEEP = 40
HEAT_HALF_LIFE_DAYS = 3.0
COOL_AFTER = timedelta(days=14)
CLOSE_AFTER = timedelta(days=45)


@dataclass
class ThreadOutcome:
    changed: list[str] = field(default_factory=list)
    opened: list[str] = field(default_factory=list)
    assigned: int = 0
    before: dict[str, float] = field(default_factory=dict)
    after: dict[str, float] = field(default_factory=dict)
    cost_usd: float = 0.0
    called_model: bool = False


def _event_line(event: Event, summary: dict) -> dict:
    return {
        "event_id": event.event_id,
        "first_seen": summary["first_available_at"][:16],
        "type": summary["event_type"],
        "what": summary["title"],
        "direction": summary["direction"],
        "strength": summary["strength"],
        "credibility": summary["credibility"],
        "sources": summary["n_sources"],
        "reports": summary["n_items"],
        "entities": sorted({e for m in event.current() for e in m.ents})[:6],
    }


def _thread_view(thread: ThreadVersion) -> dict:
    return {
        "thread_key": thread.thread_key, "scope": thread.scope, "title": thread.title,
        "status": thread.status, "stance": round(thread.stance, 3), "weight": round(thread.weight, 3),
        "heat": round(thread.heat, 3), "summary": thread.summary,
        "recent_timeline": thread.timeline[-6:], "catalysts": thread.catalysts,
        "as_of": thread.as_of.isoformat(),
    }


class ThreadKeeper:
    def __init__(self, research: ResearchStore, llm: LLMClient | None, run_label: str, *, model: str,
                 effort: str | None = "medium", now: Callable[[], datetime] = utc_now) -> None:
        self.research = research
        self.llm = llm
        self.run_label = run_label
        self.model = model
        self.effort = effort
        self._now = now
        self.prompt = load_prompt("threads")
        # Every prompt version is kept in full, so a stored run can be read again later.
        research.save_prompt(self.prompt.version, self.prompt.text, now())

    def current(self, as_of: datetime, instrument: str) -> dict[str, ThreadVersion]:
        threads = self.research.threads_as_of(self.run_label, as_of)
        return {k: t for k, t in threads.items() if t.scope in (instrument, "macro")}

    def seed(self, as_of: datetime, seeds: Sequence[dict]) -> int:
        """Create the configured starting threads (live runs only) that do not exist yet.

        A seed whose key was ever written is left alone, so a thread the model closed is
        not reopened by the configuration.
        """
        existing = self.research.threads_as_of(self.run_label, as_of)
        todo = [seed for seed in seeds if str(seed["key"]) not in existing]
        if not todo:
            return 0
        made = 0
        with self.research.tx():
            for seed in todo:
                key = str(seed["key"])
                self.research.save_thread(self.run_label, ThreadVersion(
                    thread_key=key, version=0, as_of=as_of, scope=str(seed.get("scope", "macro")),
                    title=str(seed.get("title", key)), status="active", summary="", stance=0.0, weight=0.3,
                    heat=0.0, timeline=[], catalysts=[], changed_by="seed",
                ), self._now())
                made += 1
        return made

    def update(self, as_of: datetime, instrument: str, events: Sequence[Event], market_line: str,
               source_weights: dict | None = None) -> ThreadOutcome:
        outcome = ThreadOutcome()
        threads = self.current(as_of, instrument)
        outcome.before = {k: t.stance for k, t in threads.items()}
        fresh = [e for e in events if not e.thread_key]
        summaries = {e.event_id: e.summary(source_weights) for e in fresh}
        from .cluster import importance

        fresh.sort(key=lambda e: importance(summaries[e.event_id]), reverse=True)
        fresh = fresh[:MAX_EVENTS]
        updates: dict[str, dict] = {}
        new_threads: dict[str, dict] = {}
        assignments: dict[str, str] = {}
        if fresh and self.llm is not None:
            payload = {
                "decision_time": as_of.isoformat(),
                "instrument": instrument,
                "market": market_line,
                "threads": [_thread_view(t) for t in threads.values() if t.status != "closed"],
                "closed_threads": [k for k, t in threads.items() if t.status == "closed"],
                "new_events": [_event_line(e, summaries[e.event_id]) for e in fresh],
            }
            request = LLMRequest(
                purpose="threads", model=self.model, prompt_version=self.prompt.version, system=self.prompt.text,
                user=json.dumps(payload, ensure_ascii=False, indent=1), schema=threads_schema(),
                effort=self.effort, max_tokens=answer_tokens(self.model, self.effort),
            )
            result = self.llm.call(request)
            outcome.cost_usd = result.cost_usd
            outcome.called_model = True
            data = result.data or {}
            valid_events = {e.event_id for e in fresh}
            for raw in data.get("new_threads") or []:
                key = str(raw.get("thread_key") or "").strip().lower()
                if KEY_RE.match(key):
                    (updates if key in threads else new_threads)[key] = raw
            for raw in data.get("updates") or []:
                key = str(raw.get("thread_key") or "").strip().lower()
                if key in threads:
                    updates[key] = raw
                elif KEY_RE.match(key):
                    new_threads.setdefault(key, raw)
            for raw in data.get("assignments") or []:
                key = str(raw.get("thread_key") or "").strip().lower()
                if raw.get("event_id") in valid_events and (key in threads or key in new_threads):
                    assignments[raw["event_id"]] = key
        now = self._now()
        with self.research.tx():
            for event_id, key in assignments.items():
                self.research.set_event_thread(self.run_label, event_id, key)
            if outcome.called_model:
                for event in fresh:
                    if event.event_id not in assignments:
                        self.research.set_event_thread(self.run_label, event.event_id, NO_THREAD)
            outcome.assigned = len(assignments)
            heat = self._heat(as_of, instrument, assignments)
            for key, raw in new_threads.items():
                self.research.save_thread(self.run_label, self._version(None, key, raw, as_of, heat.get(key, 0.0),
                                                                        instrument), now)
                outcome.opened.append(key)
                outcome.after[key] = clamp(raw.get("stance"), -1, 1, 0.0)
            for key, thread in threads.items():
                raw = updates.get(key)
                new_heat = heat.get(key, 0.0)
                if raw is not None:
                    version = self._version(thread, key, raw, as_of, new_heat, instrument)
                else:
                    version = self._quiet(thread, as_of, new_heat)
                    if version is None:
                        continue
                self.research.save_thread(self.run_label, version, now)
                outcome.changed.append(key)
                outcome.after[key] = version.stance
        return outcome

    def _version(self, old: ThreadVersion | None, key: str, raw: dict, as_of: datetime, heat: float,
                 instrument: str) -> ThreadVersion:
        timeline = list(old.timeline) if old else []
        for entry in raw.get("timeline_add") or []:
            if entry.get("event"):
                timeline.append({"date": str(entry.get("date") or "")[:10], "event": str(entry["event"])[:300]})
        catalysts = [
            {"date": (str(c["date"])[:10] if c.get("date") else None), "what": str(c.get("what") or "")[:200]}
            for c in raw.get("catalysts") or [] if c.get("what")
        ]
        today = as_of.date().isoformat()
        catalysts = [c for c in catalysts if not c["date"] or c["date"] >= today]
        status = raw.get("status") if raw.get("status") in THREAD_STATUS else (old.status if old else "active")
        scope = str(raw.get("scope") or (old.scope if old else instrument))
        if scope not in ("macro", instrument):
            scope = old.scope if old else instrument
        return ThreadVersion(
            # version 0: the number is assigned when the version is stored
            thread_key=key, version=0, as_of=as_of, scope=scope,
            title=str(raw.get("title") or (old.title if old else key))[:120], status=status,
            summary=str(raw.get("summary") or (old.summary if old else ""))[:1200],
            stance=clamp(raw.get("stance"), -1, 1, old.stance if old else 0.0),
            weight=clamp(raw.get("weight"), 0, 1, old.weight if old else 0.3),
            heat=heat, timeline=timeline[-TIMELINE_KEEP:], catalysts=catalysts[:12],
            changed_by=f"{self.model}: {str(raw.get('change_note') or '')[:300]}",
        )

    def _quiet(self, thread: ThreadVersion, as_of: datetime, heat: float) -> ThreadVersion | None:
        """Code rules for threads nothing happened to: heat decays, quiet threads cool and close."""
        last_activity = self._last_activity(thread)
        status = thread.status
        if status == "active" and as_of - last_activity > COOL_AFTER:
            status = "cooling"
        elif status == "cooling" and as_of - last_activity > CLOSE_AFTER:
            status = "closed"
        if status == thread.status and abs(heat - thread.heat) < 0.05:
            return None
        return ThreadVersion(
            thread_key=thread.thread_key, version=0, as_of=as_of, scope=thread.scope,
            title=thread.title, status=status, summary=thread.summary, stance=thread.stance,
            weight=thread.weight * (0.7 if status != thread.status else 1.0), heat=heat,
            timeline=thread.timeline, catalysts=thread.catalysts, changed_by="rule: quiet thread",
        )

    def _last_activity(self, thread: ThreadVersion) -> datetime:
        """Latest timeline date, or when the thread was opened if it has no timeline yet."""
        latest = None
        for entry in thread.timeline:
            try:
                day = datetime.fromisoformat(str(entry.get("date"))[:10]).replace(tzinfo=thread.as_of.tzinfo)
            except ValueError:
                continue
            latest = day if latest is None or day > latest else latest
        if latest is not None:
            return latest + timedelta(days=1)  # a dated entry counts until the end of its day
        return self.research.thread_started(self.run_label, thread.thread_key) or thread.as_of

    def _heat(self, as_of: datetime, instrument: str, new_assignments: dict[str, str]) -> dict[str, float]:
        """Decayed count of events per thread over the last week (half-life three days)."""
        counts: dict[str, float] = {}
        rows = self.research.events_between(self.run_label, instrument, as_of - timedelta(days=7), as_of)
        for row in rows:
            key = new_assignments.get(row["event_id"]) or row.get("thread_key")
            if not key or key == NO_THREAD:
                continue
            age = (as_of - from_iso(row["last_available_at"])).total_seconds() / 86400
            counts[key] = counts.get(key, 0.0) + 0.5 ** (max(age, 0) / HEAT_HALF_LIFE_DAYS) * \
                (1 + math.log1p(row.get("n_sources") or 1))
        return {key: round(1 - math.exp(-value / 4), 4) for key, value in counts.items()}
