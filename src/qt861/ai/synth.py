"""Step 4: the synthesis. Reads the previous state, threads, events and market data at a
decision time, updates the global state by difference, and produces the signals.

Stability: the signal fields are sampled several times (``samples``, plan: 3) and the
median is kept, because the current models accept no temperature setting. The first call
also writes the state update; the extra samples answer the signal fields only. All calls
share one cached prefix (system prompt plus context), so the extra samples cost little.
"""

from __future__ import annotations

import json
import logging
import statistics
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime

from ..clock import to_iso, utc_now
from ..store.research_db import ResearchStore, StateVersion
from .llm import LLMClient, LLMError, LLMRequest, clamp
from .prompts import load_prompt
from .schemas import REGIMES, STATE_SECTIONS, rebuild_schema, signals_only_schema, synth_schema

logger = logging.getLogger(__name__)

HORIZONS = ("1d", "1w", "1m")
TASK_UPDATE = (
    "Task: update. Update the state document by difference (section_updates) and give the "
    "signals, thread_scores, rationale, evidence_event_ids and watch_next for this decision."
)
TASK_SIGNALS = (
    "Task: signals only. Read the same context independently and give only the signal fields "
    "and a short rationale for this decision. The state update is handled separately."
)


@dataclass
class SynthContext:
    decision_time: datetime
    kind: str
    instrument: str
    previous_state: dict
    recent_changelog: list
    threads: list
    events: list
    attention_z: float | None
    market: dict
    macro: dict
    previous_signals: dict | None
    window_start: datetime | None = None

    def to_json(self) -> str:
        payload = {
            "decision_time": self.decision_time.isoformat(),
            "kind": self.kind,
            "instrument": self.instrument,
            "window_start": self.window_start.isoformat() if self.window_start else None,
            "previous_state": self.previous_state,
            "recent_changelog": self.recent_changelog,
            "previous_signals": self.previous_signals,
            "threads": self.threads,
            "events": self.events,
            "attention_z": self.attention_z,
            "market": self.market,
            "macro": self.macro,
        }
        return json.dumps(payload, ensure_ascii=False, default=str, indent=1)


@dataclass
class SynthOutcome:
    state: StateVersion
    signals: dict
    main: dict
    samples: list[dict]
    served_models: list[str]
    model_id: str
    prompt_version: str
    cost_usd: float
    synth_run_id: str
    evidence_event_ids: list[str] = field(default_factory=list)


def median_signals(samples: Sequence[dict]) -> dict:
    """Median of every numeric signal field; the most common regime (ties go to the first)."""
    out: dict = {}
    numeric = [f"bias_{h}" for h in HORIZONS] + [f"conviction_{h}" for h in HORIZONS] + \
        ["event_risk", "novelty", "dispersion"]
    for name in numeric:
        low = -1.0 if name.startswith("bias") else 0.0
        values = [clamp(s.get(name), low, 1.0) for s in samples]
        values = [v for v in values if v is not None]
        out[name] = round(statistics.median(values), 4) if values else 0.0
        out[f"{name}_spread"] = round(max(values) - min(values), 4) if len(values) > 1 else 0.0
    regimes = [s.get("regime") for s in samples if s.get("regime") in REGIMES]
    if regimes:
        counts = Counter(regimes)
        top = max(counts.values())
        out["regime"] = next(r for r in regimes if counts[r] == top)
    else:
        out["regime"] = None
    return out


def apply_updates(previous: dict, updates: Sequence[dict]) -> tuple[dict, list]:
    state = {section: str(previous.get(section, "")) for section in STATE_SECTIONS}
    changelog = []
    for update in updates:
        section = update.get("section")
        if section not in STATE_SECTIONS:
            continue
        text = str(update.get("new_text") or "").strip()
        if not text or text == state[section]:
            continue
        state[section] = text[:2000]
        changelog.append({"section": section, "reason": str(update.get("reason") or "")[:500],
                          "evidence_event_ids": list(update.get("evidence_event_ids") or [])[:10]})
    return state, changelog


class Synthesizer:
    def __init__(self, research: ResearchStore, llm: LLMClient, run_label: str, *, model: str,
                 effort: str | None = "high", samples: int = 3, now: Callable[[], datetime] = utc_now) -> None:
        self.research = research
        self.llm = llm
        self.run_label = run_label
        self.model = model
        self.effort = effort
        self.samples = max(1, samples)
        self._now = now
        self.prompt = load_prompt("synth")

    def _request(self, context_json: str, task: str, purpose: str, schema: dict, max_tokens: int) -> LLMRequest:
        return LLMRequest(
            purpose=purpose, model=self.model, prompt_version=self.prompt.version, system=self.prompt.text,
            user=[{"type": "text", "text": context_json, "cache_control": {"type": "ephemeral"}},
                  {"type": "text", "text": task}],
            schema=schema, effort=self.effort, max_tokens=max_tokens,
        )

    def run(self, ctx: SynthContext) -> SynthOutcome:
        context_json = ctx.to_json()
        # A retry of a failed decision gets its own record: the table is append-only.
        attempt = self.research.synth_attempts(self.run_label, ctx.instrument, ctx.kind, ctx.decision_time) + 1
        synth_run_id = (f"{self.run_label}|{ctx.instrument}|{ctx.kind}|{to_iso(ctx.decision_time)}|"
                        f"{self.prompt.version}|{attempt}")
        record = {
            "run_id": synth_run_id, "run_label": self.run_label, "instrument": ctx.instrument, "kind": ctx.kind,
            "as_of": to_iso(ctx.decision_time), "model": self.model, "prompt_version": self.prompt.version,
            "input_json": context_json,
        }
        try:
            main = self.llm.call(self._request(context_json, TASK_UPDATE, f"synth_{ctx.kind}", synth_schema(), 32_000))
        except LLMError as exc:
            self.research.save_synth_run({**record, "created_at": to_iso(self._now()), "status": "failed",
                                          "error": str(exc)[:2000], "signal_run_id": None, "output_json": None})
            raise
        outputs, served, cost = [main.data], [main.served_model], main.cost_usd
        if self.samples > 1:
            def sample(_):
                try:
                    return self.llm.call(self._request(context_json, TASK_SIGNALS, f"synth_{ctx.kind}_sample",
                                                       signals_only_schema(), 16_000))
                except LLMError as exc:
                    logger.warning("extra synthesis sample failed: %s", exc)
                    return None

            with ThreadPoolExecutor(max_workers=self.samples - 1) as pool:
                for result in pool.map(sample, range(self.samples - 1)):
                    if result is not None:
                        outputs.append(result.data)
                        served.append(result.served_model)
                        cost += result.cost_usd
        signals = median_signals(outputs)
        known_events = {e.get("event_id") for e in ctx.events}
        data = main.data or {}
        state, changelog = apply_updates(ctx.previous_state, data.get("section_updates") or [])
        previous = self.research.state_as_of(self.run_label, ctx.instrument, ctx.decision_time)
        version = StateVersion(
            instrument=ctx.instrument, version=(previous.version + 1) if previous else 1,
            as_of=ctx.decision_time, state=state, changelog=changelog,
            changed_by=f"{ctx.kind}:{main.served_model}",
        )
        evidence = [e for e in data.get("evidence_event_ids") or [] if e in known_events]
        with self.research.tx():
            self.research.save_state(self.run_label, version, self._now())
            self.research.save_synth_run({
                **record, "created_at": to_iso(self._now()), "status": "ok", "error": None, "signal_run_id": None,
                "output_json": json.dumps({"main": data, "samples": outputs[1:], "served_models": served,
                                           "median": signals}, ensure_ascii=False),
            })
        return SynthOutcome(
            state=version, signals=signals, main=data, samples=outputs, served_models=served,
            model_id=main.served_model, prompt_version=self.prompt.version, cost_usd=cost,
            synth_run_id=synth_run_id, evidence_event_ids=evidence,
        )

    def rebuild(self, ctx: SynthContext, rolling_state: dict) -> dict:
        """Weekly drift check: a fresh state from threads and data, compared with the rolling one."""
        prompt = load_prompt("rebuild")
        payload = json.loads(ctx.to_json())
        payload.pop("previous_state", None)
        payload.pop("recent_changelog", None)
        payload.pop("events", None)
        payload["rolling_state"] = rolling_state
        request = LLMRequest(
            purpose="rebuild", model=self.model, prompt_version=prompt.version, system=prompt.text,
            user=json.dumps(payload, ensure_ascii=False, indent=1), schema=rebuild_schema(),
            effort=self.effort, max_tokens=32_000,
        )
        result = self.llm.call(request)
        data = result.data or {}
        state = {section: str((data.get("state") or {}).get(section, ""))[:2000] for section in STATE_SECTIONS}
        label = f"{self.run_label}#rebuild"
        previous = self.research.state_as_of(label, ctx.instrument, ctx.decision_time)
        self.research.save_state(label, StateVersion(
            instrument=ctx.instrument, version=(previous.version + 1) if previous else 1, as_of=ctx.decision_time,
            state=state, changelog=data.get("divergences") or [], changed_by=f"rebuild:{result.served_model}",
        ), self._now())
        return {"state": state, "divergences": data.get("divergences") or [], "cost_usd": result.cost_usd}
