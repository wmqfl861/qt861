"""The AI pipeline end to end, one decision at a time. Live runs and replays share it.

A cycle at decision time T, per instrument:

1. extract new archive items (live; replays extract in bulk beforehand);
2. cluster the items visible by T into events;
3. update the narrative threads with the new events (model);
4. synthesise: state update and signals (model, median of samples);
5. compute the bottom-up signal and attention (code);
6. freeze the signal rows (live: the main signal table; replay: the replay's own table);
7. daily runs: write the Chinese briefing; Sundays: rebuild the state from the threads
   and record where the rolling state drifted.

Every input is read as of T: news by visibility time, threads and state by version time,
market data by bar close, macro data by release time.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from ..clock import from_iso, to_iso, utc_now
from ..config import Paths, Settings
from ..store.news_db import ItemVersion, NewsStore
from ..store.research_db import ResearchStore
from ..store.signals import MAX_LIVE_LAG, HorizonSignal, SignalRun, SignalStore
from .aggregate import VERSION as BOTTOM_UP_VERSION
from .aggregate import attention_z, bottom_up
from .cluster import Clusterer, Event, importance
from .endpoint import Endpoint
from .extract import Extractor, ExtractStats, available_at
from .llm import LLMClient, LLMError
from .synth import HORIZONS, SynthContext, Synthesizer
from .threads import ThreadKeeper

logger = logging.getLogger(__name__)

WINDOWS = {"rolling": timedelta(hours=4), "daily": timedelta(hours=24)}
MAX_WINDOW = {"rolling": timedelta(hours=48), "daily": timedelta(hours=72)}
#: Events not yet given to the thread step are picked up for this long (missed cycles,
#: windows with more events than one thread call takes).
THREAD_LOOKBACK = timedelta(hours=72)
EVENT_LIMIT = {"rolling": 40, "daily": 80}
#: A live signal must be written within ``MAX_LIVE_LAG`` of its decision time. The model
#: steps start only with this much time left (threads and synthesis, then synthesis alone);
#: otherwise the code signal is all the decision writes.
TIME_NEEDED = {"rolling": (timedelta(minutes=20), timedelta(minutes=12)),
               "daily": (timedelta(minutes=30), timedelta(minutes=20))}
#: Catch-up extraction runs before a live decision only this soon after its decision time.
EXTRACT_BEFORE_DECISION = timedelta(minutes=10)
#: Run labels whose spend counts against the live daily cap (see ``Pipeline._capped``).
CAPPED_LABELS = ("live", "check")


@dataclass(frozen=True)
class ModelPlan:
    extract_model: str
    rolling_model: str
    daily_model: str
    threads_model: str
    extract_effort: str | None = "low"
    extract_thinking_off: bool = True
    rolling_effort: str | None = "high"
    daily_effort: str | None = "high"
    threads_effort: str | None = "medium"
    samples: int = 3

    @classmethod
    def live(cls, settings: Settings, endpoint: Endpoint | None = None) -> ModelPlan:
        """The models of ``settings.yaml``; ``QT861_AI_MODEL`` and ``QT861_AI_EFFORT``
        replace them for every role (see :mod:`qt861.ai.endpoint`)."""
        get = settings.get
        endpoint = endpoint or Endpoint.from_env()
        model, effort = endpoint.model, endpoint.effort
        return cls(
            extract_model=model or get("ai.extract_model", "claude-haiku-5-5"),
            rolling_model=model or get("ai.rolling_model", "claude-opus-5-5"),
            daily_model=model or get("ai.daily_model", "claude-fable-5-2"),
            threads_model=model or get("ai.threads_model", "claude-opus-5-5"),
            extract_effort=effort or get("ai.extract_effort", "low"),
            extract_thinking_off=bool(get("ai.extract_thinking_off", True)) and not effort,
            rolling_effort=effort or get("ai.rolling_effort", "high"),
            daily_effort=effort or get("ai.daily_effort", "high"),
            threads_effort=effort or get("ai.threads_effort", "medium"),
            samples=int(get("ai.signal_samples", 3)),
        )

    @classmethod
    def clean_window(cls, settings: Settings) -> ModelPlan:
        """Older models whose training data ends before the replayed period."""
        get = settings.get
        synth = get("replay.clean_window.synth_model", "claude-opus-4-6")
        return cls(
            extract_model=get("replay.clean_window.extract_model", "claude-haiku-4-5"),
            rolling_model=synth, daily_model=synth, threads_model=synth,
            extract_effort=None, extract_thinking_off=False,
            rolling_effort=get("replay.clean_window.synth_effort", "high"),
            daily_effort=get("replay.clean_window.synth_effort", "high"),
            threads_effort=get("replay.clean_window.threads_effort", "medium"),
            samples=int(get("ai.signal_samples", 3)),
        )

    def models(self) -> set[str]:
        return {self.extract_model, self.rolling_model, self.daily_model, self.threads_model}


@dataclass
class CycleResult:
    instrument: str
    kind: str
    as_of: datetime
    ok: bool = True
    signal_run_ids: list[str] = field(default_factory=list)
    cost_usd: float = 0.0
    events: int = 0
    threads_changed: list[str] = field(default_factory=list)
    signals: dict = field(default_factory=dict)
    bottom_up: dict = field(default_factory=dict)
    briefing: Path | None = None
    error: str | None = None
    #: The decision was already frozen by an earlier run; nothing was written.
    skipped: bool = False
    #: Steps that failed without stopping the decision (for example the thread update).
    warnings: list[str] = field(default_factory=list)

    def describe(self) -> str:
        if not self.ok:
            return f"{self.instrument} {self.kind} {to_iso(self.as_of)} FAILED: {self.error}"
        if self.skipped:
            return f"{self.instrument} {self.kind} {to_iso(self.as_of)}: already done, nothing written"
        bias = " ".join(f"{h}={self.signals.get(f'bias_{h}', 0):+.2f}" for h in HORIZONS) if self.signals else "-"
        text = (f"{self.instrument} {self.kind} {to_iso(self.as_of)}: {self.events} events, "
                f"threads changed {len(self.threads_changed)}, bias {bias}, cost {self.cost_usd:.3f} USD")
        return text + "".join(f"\n  warning: {w}" for w in self.warnings)


class Pipeline:
    def __init__(
        self,
        *,
        paths: Paths,
        settings: Settings,
        instruments: Sequence,
        news: NewsStore,
        research: ResearchStore,
        signals: SignalStore,
        llm: LLMClient | None,
        run_label: str = "live",
        mode: str = "live",
        models: ModelPlan,
        seed_threads: bool = True,
        exclude_sources: Sequence[str] = (),
        item_filter: Callable[[ItemVersion, datetime], bool] | None = None,
        backfill_delay: timedelta | None = None,
        briefings_dir: Path | None = None,
        briefing: bool | None = None,
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        self.paths = paths
        self.settings = settings
        self.instruments = list(instruments)
        self.news = news
        self.research = research
        self.signals = signals
        self.llm = llm
        self.run_label = run_label
        self.mode = mode
        self.models = models
        self.seed_threads = seed_threads
        self.exclude = set(exclude_sources)
        #: Replays: drop items a decision at that time must not see (e.g. X accounts added later).
        self.item_filter = item_filter
        self.backfill_delay = backfill_delay or timedelta(
            minutes=float(settings.get("ai.backfill_delay_minutes", 15)))
        self.briefings_dir = briefings_dir or paths.briefings
        #: Daily runs write the Chinese briefing (default: live runs only).
        self.write_briefings = (mode == "live") if briefing is None else briefing
        self._now = now
        self.source_weights = dict(settings.get("ai.source_weights", {}) or {})
        self.half_lives = dict(settings.get("ai.decay_half_life_hours", {}) or {})
        self.clusterer = Clusterer(research, run_label, source_weights=self.source_weights)
        self._views: dict[str, tuple] = {}
        self._macro: dict[str, object] = {}
        self.categories = {sid: rec.category for sid, rec in news.source_records().items()}

    # ---------------------------------------------------------------- helpers

    def extractor(self) -> Extractor:
        if self.llm is None:
            raise LLMError("no model client configured")
        return Extractor(self.news, self.research, self.llm, self.instruments, model=self.models.extract_model,
                         effort=self.models.extract_effort, thinking_off=self.models.extract_thinking_off,
                         backfill_delay=self.backfill_delay, exclude_sources=sorted(self.exclude),
                         credibility_caps=self.settings.get("ai.credibility_caps"), now=self._now)

    def extract_pending(self) -> ExtractStats:
        budget = self.extract_budget_left()
        if budget is not None and budget <= 0:
            stats = ExtractStats(stopped="daily AI budget for extraction used up")
            logger.warning("extraction skipped: %s", stats.stopped)
            return stats
        return self.extractor().run_pending(max_cost_usd=budget)

    def _spent_today(self) -> dict:
        """Today's spend under the daily cap: the live run and its test decisions."""
        today = self._now().replace(hour=0, minute=0, second=0, microsecond=0)
        total: dict[str, dict] = {}
        for label in sorted({self.run_label, *CAPPED_LABELS}) if self._capped else [self.run_label]:
            for key, row in self.research.spend(since=today, run_label=label).items():
                total.setdefault(key, {"cost": 0.0})["cost"] += row["cost"] or 0
        return total

    @property
    def _capped(self) -> bool:
        """Under ``ai.daily_budget_usd``: the live run, and the test decisions of `run --once`
        and `ai cycle`, which extract the live backlog and are paid from the same account.
        Replays have their own ``--budget``."""
        return self.mode == "live" or self.run_label in CAPPED_LABELS

    def budget_left(self) -> float | None:
        """USD left today under ``ai.daily_budget_usd``."""
        limit = self.settings.get("ai.daily_budget_usd")
        if limit is None or not self._capped:
            return None
        return float(limit) - sum(v["cost"] or 0 for v in self._spent_today().values())

    def extract_budget_left(self) -> float | None:
        """Extraction may use ``ai.extract_budget_share`` of the daily budget, so that a
        burst of news never leaves the decisions without their model steps."""
        limit = self.settings.get("ai.daily_budget_usd")
        if limit is None or not self._capped:
            return None
        spent = self._spent_today()
        share = float(self.settings.get("ai.extract_budget_share", 0.3))
        extract_spent = sum(v["cost"] or 0 for key, v in spent.items() if key.startswith("extract:"))
        total_spent = sum(v["cost"] or 0 for v in spent.values())
        return min(float(limit) * share - extract_spent, float(limit) - total_spent)

    def live_time_left(self, as_of: datetime) -> timedelta | None:
        """Time left to write a live signal for ``as_of`` (None outside live runs)."""
        if self.mode != "live":
            return None
        return as_of + MAX_LIVE_LAG - self._now()

    def market_snapshot(self, instrument, as_of: datetime) -> dict:
        from ..market.snapshot import MarketView

        cached = self._views.get(instrument.code)
        if cached is None or not (cached[0] <= as_of <= cached[1]):
            span = timedelta(days=0 if self.mode == "live" else 90)
            view = MarketView(self.paths.market, instrument, as_of, as_of + span)
            cached = (as_of, as_of + span, view)
            self._views[instrument.code] = cached
        return cached[2].snapshot(as_of)

    def macro_snapshot(self, instrument, as_of: datetime) -> dict:
        from ..macro.snapshot import MacroView

        # Live: reload every cycle (new releases and calendar imports). Replays: load once.
        view = self._macro.get(instrument.code) if self.mode != "live" else None
        if view is None:
            view = MacroView(self.paths.macro, instrument)
            self._macro[instrument.code] = view
        return view.snapshot(as_of)

    def _extraction_rows(self, instrument, start: datetime, as_of: datetime) -> list[dict]:
        """Relevant extractions for items that became visible in ``(start, as_of]``."""
        items = self.news.items_as_of(as_of, since=start, backfill_delay=self.backfill_delay)
        items = [i for i in items if i.source_id not in self.exclude
                 and (self.item_filter is None or self.item_filter(i, as_of))]
        rows = self.research.extractions_for([i.item_version_id for i in items], self.models.extract_model,
                                             self.extractor_prompt_version())
        out = []
        for item in items:
            row = rows.get(item.item_version_id)
            if not row or not row["relevant"] or instrument.code not in row["instruments"]:
                continue
            row = dict(row)
            row["available_at"] = to_iso(item.available_at)  # the archive's rule is authoritative
            out.append(row)
        return out

    def extractor_prompt_version(self) -> str:
        from .prompts import load_prompt

        return load_prompt("extract").version

    def update_events(self, instrument, as_of: datetime) -> None:
        name = f"clustered:{self.run_label}:{instrument.code}"
        last = self.research.get_cursor(name)
        # One day of overlap picks up items whose extraction finished after the last pass.
        start = (from_iso(last) - timedelta(days=1)) if last else as_of - timedelta(days=7)
        rows = self._extraction_rows(instrument, start, as_of)
        # Older items extracted since the last pass (a model outage, an item that kept
        # failing, history extracted later) join their events too, however late.
        passed_at = self.research.get_cursor(f"clustered_at:{self.run_label}:{instrument.code}")
        if last and passed_at:
            rows += self._late_rows(instrument, start, as_of, from_iso(passed_at) - timedelta(minutes=5))
        pass_time = self._now()
        self.clusterer.add(instrument.code, rows, self.categories, pass_time)
        self.research.set_cursor(name, to_iso(as_of), pass_time)
        self.research.set_cursor(f"clustered_at:{self.run_label}:{instrument.code}", to_iso(pass_time), pass_time)

    def _late_rows(self, instrument, start: datetime, as_of: datetime, created_after: datetime) -> list[dict]:
        ids = self.research.extraction_ids_created_after(self.models.extract_model, self.extractor_prompt_version(),
                                                         created_after)
        if not ids:
            return []
        rows = self.research.extractions_for(ids, self.models.extract_model, self.extractor_prompt_version())
        out = []
        for item in self.news.versions_by_ids(ids):
            seen = available_at(item, self.backfill_delay)
            if seen is None or seen > start or seen > as_of:  # newer ones are in the window already
                continue
            if item.source_id in self.exclude or (self.item_filter is not None and not self.item_filter(item, as_of)):
                continue
            row = rows.get(item.item_version_id)
            if not row or not row["relevant"] or instrument.code not in row["instruments"]:
                continue
            row = dict(row)
            row["available_at"] = to_iso(seen)
            out.append(row)
        return out

    def _window_start(self, instrument, kind: str, as_of: datetime) -> datetime:
        """News since the previous run of this kind; the first run looks back the longest."""
        last = self.research.last_synth(self.run_label, instrument.code, kind)
        start = from_iso(last["as_of"]) if last else as_of - MAX_WINDOW[kind]
        if start >= as_of:
            start = as_of - WINDOWS[kind]
        return max(start, as_of - MAX_WINDOW[kind])

    def _previous_signals(self, instrument, kind: str, as_of: datetime) -> dict | None:
        rows = self.signals.rows(instrument=instrument.code, mode=self.mode, kind=kind, end=as_of)
        rows = [r for r in rows if r.as_of < as_of]
        if not rows:
            return None
        last_run = rows[-1].run_id
        return {
            "as_of": to_iso(rows[-1].as_of),
            **{r.horizon: {"bias": r.score, "conviction": r.conviction} for r in rows if r.run_id == last_run},
        }

    # ------------------------------------------------------------------- cycle

    def cycle(self, kind: str, as_of: datetime, *, extract: bool = True) -> list[CycleResult]:
        if kind not in WINDOWS:
            raise ValueError(f"unknown kind {kind}")
        results = []
        left = self.live_time_left(as_of)
        if extract and self.llm is not None and (left is None or MAX_LIVE_LAG - left <= EXTRACT_BEFORE_DECISION):
            # A late catch-up run leaves the backlog to the extraction job: the decision
            # must be written within the hour.
            try:
                stats = self.extract_pending()
                logger.info("extract: %s", stats.describe())
            except Exception as exc:
                logger.warning("extraction failed, continuing with what is stored: %s", exc)
        for instrument in self.instruments:
            if not instrument.enabled:
                continue
            spent = self.llm.spent_usd if self.llm is not None else 0.0
            try:
                result = self._cycle_one(instrument, kind, as_of, spent=spent)
            except Exception as exc:  # one instrument failing must not stop the others
                logger.exception("%s %s cycle failed", instrument.code, kind)
                result = CycleResult(instrument.code, kind, as_of, ok=False, error=f"{type(exc).__name__}: {exc}")
            if self.llm is not None:
                # Every billed call of the decision, also one that failed: a cut-off answer is paid.
                result.cost_usd = self.llm.spent_usd - spent
            results.append(result)
        if self.mode == "live":
            self.export()
        return results

    def _cycle_one(self, instrument, kind: str, as_of: datetime, *, spent: float = 0.0) -> CycleResult:
        """``spent`` is what the client had spent before this decision, for the briefing's cost line."""
        result = CycleResult(instrument.code, kind, as_of)
        if self.signals.has_run(instrument.code, kind, as_of, self.mode):
            result.skipped = True
            return result
        if self.seed_threads:
            ThreadKeeper(self.research, None, self.run_label, model=self.models.threads_model, now=self._now) \
                .seed(as_of - timedelta(seconds=1), instrument.thread_seeds)
        self.update_events(instrument, as_of)
        window_start = self._window_start(instrument, kind, as_of)
        lookback = self.clusterer.events_as_of(instrument.code, as_of - timedelta(days=60), as_of)
        market = self.market_snapshot(instrument, as_of)
        attention = attention_z(lookback, as_of)
        max_seen = max((from_iso(m.at) for e in lookback for m in e.current()), default=None)

        # 1. The code signal first: it needs no model, so a model outage never stops it.
        code_signal = bottom_up(lookback, as_of, half_lives=self.half_lives, source_weights=self.source_weights,
                                scale=float(self.settings.get("ai.bottom_up_scale", 1.5)))
        result.bottom_up = code_signal
        if kind == "rolling" and not self.signals.has_run(instrument.code, "bottom_up", as_of, self.mode):
            result.signal_run_ids.append(self._write_bottom_up(instrument, as_of, code_signal, attention, max_seen))

        budget = self.budget_left()
        use_model = self.llm is not None and (budget is None or budget > 0)
        if self.llm is not None and not use_model:
            result.warnings.append("daily AI budget used up: only the code signal was written")
            logger.warning("daily AI budget used up: only the code signal runs at %s", to_iso(as_of))
        need_all, need_synth = TIME_NEEDED[kind]
        left = self.live_time_left(as_of)
        if use_model and left is not None and left < need_all:
            # Paid model calls whose signal would be refused as too late: skip them.
            result.warnings.append(f"too late for the model steps ({_minutes(left)} left to write a live "
                                   "signal): only the code signal was written")
            logger.warning("%s %s at %s: too late for the model steps", instrument.code, kind, to_iso(as_of))
            use_model = False
        if not use_model:
            result.events = len(self.clusterer.events_as_of(instrument.code, window_start, as_of))
            return result

        # 2. Threads. If this step fails, whatever the error, the stored threads stay as
        #    they were and the synthesis still runs; the events stay unassigned and are
        #    retried next time.
        keeper = ThreadKeeper(self.research, self.llm, self.run_label, model=self.models.threads_model,
                              effort=self.models.threads_effort, now=self._now)
        pending = self.clusterer.events_as_of(instrument.code, as_of - THREAD_LOOKBACK, as_of)
        try:
            outcome = keeper.update(as_of, instrument.code, pending, _market_line(market), self.source_weights)
            result.threads_changed = outcome.changed + outcome.opened
        except Exception as exc:
            result.warnings.append(f"thread update failed: {type(exc).__name__}: {exc}")
            logger.warning("thread update failed at %s: %s: %s", to_iso(as_of), type(exc).__name__, exc)
        events = self.clusterer.events_as_of(instrument.code, window_start, as_of)
        result.events = len(events)
        left = self.live_time_left(as_of)
        if left is not None and left < need_synth:
            result.warnings.append(f"too late for the synthesis ({_minutes(left)} left to write a live signal)")
            logger.warning("%s %s at %s: too late for the synthesis", instrument.code, kind, to_iso(as_of))
            return result

        # 3. Synthesis: freeze the top-down signal first, then store the new state. A
        #    refused signal leaves the state as it was, so a retry starts from the same state.
        context = self._context(instrument, kind, as_of, window_start, events, market, attention)
        model = self.models.rolling_model if kind == "rolling" else self.models.daily_model
        effort = self.models.rolling_effort if kind == "rolling" else self.models.daily_effort
        synth = Synthesizer(self.research, self.llm, self.run_label, model=model, effort=effort,
                            samples=self.models.samples, now=self._now)
        outcome = synth.run(context)
        result.signals = outcome.signals
        try:
            run_id = self._write_top_down(instrument, kind, as_of, outcome, attention, max_seen)
        except Exception as exc:
            synth.fail(outcome, exc)
            raise
        synth.commit(outcome, run_id)
        result.signal_run_ids.append(run_id)
        if kind != "daily":
            return result

        # 4. Daily extras: the weekly drift check and (live) the Chinese briefing.
        rebuild = None
        if as_of.weekday() == int(self.settings.get("ai.rebuild_weekday", 6)):
            try:
                rebuild = synth.rebuild(context, outcome.state.state)
            except LLMError as exc:
                result.warnings.append(f"weekly rebuild failed: {exc}")
                logger.warning("weekly rebuild failed: %s", exc)
        if self.write_briefings:
            from .briefing import write_briefing

            result.briefing = write_briefing(
                self.briefings_dir, instrument=instrument, as_of=as_of, outcome=outcome,
                context=context, research=self.research, run_label=self.run_label,
                bottom_up=code_signal, rebuild=rebuild, news=self.news, events=events,
                source_weights=self.source_weights, now=self._now,
                timezone=self.settings.get("briefing.timezone"),
                copy_to=self.settings.get("briefing.copy_to") or (),
                cost_usd=self.llm.spent_usd - spent,  # the same figure as the cycle line
            )
        return result

    def _context(self, instrument, kind: str, as_of: datetime, window_start: datetime, events: list[Event],
                 market: dict, attention: float | None) -> SynthContext:
        previous = self.research.state_as_of(self.run_label, instrument.code, as_of)
        history = self.research.state_history(self.run_label, instrument.code, as_of - timedelta(days=3), as_of)
        changelog = [
            {"as_of": to_iso(v.as_of), **entry} for v in history for entry in v.changelog
        ][-20:]
        threads_now = self.research.threads_as_of(self.run_label, as_of)
        threads_then = self.research.threads_as_of(self.run_label, window_start)
        threads = []
        for key, thread in sorted(threads_now.items(), key=lambda kv: -kv[1].weight):
            if thread.scope not in (instrument.code, "macro"):
                continue
            before = threads_then.get(key)
            threads.append({
                "thread_key": key, "title": thread.title, "scope": thread.scope, "status": thread.status,
                "stance": round(thread.stance, 3), "weight": round(thread.weight, 3), "heat": round(thread.heat, 3),
                "summary": thread.summary, "catalysts": thread.catalysts[:6],
                "changed_since_last_run": before is None or before.version != thread.version,
                "stance_before": round(before.stance, 3) if before else None,
            })
        summaries = [e.summary(self.source_weights) for e in events]
        summaries.sort(key=importance, reverse=True)
        event_rows = [{
            "event_id": s["event_id"], "first_seen": s["first_available_at"][:16], "type": s["event_type"],
            "what": s["title"], "direction": s["direction"], "strength": s["strength"],
            "credibility": s["credibility"], "sources": s["n_sources"], "reports": s["n_items"],
            "novelty": s["novelty"], "horizon": s["horizon"], "thread": s["thread_key"],
        } for s in summaries[:EVENT_LIMIT[kind]]]
        return SynthContext(
            decision_time=as_of, kind=kind, instrument=instrument.code,
            previous_state=previous.state if previous else {},
            recent_changelog=changelog, threads=threads, events=event_rows, attention_z=attention,
            market=market, macro=self.macro_snapshot(instrument, as_of),
            previous_signals=self._previous_signals(instrument, kind, as_of), window_start=window_start,
        )

    def _valid_until(self, instrument, kind: str, as_of: datetime) -> datetime:
        """Instrument file first, then settings.yaml; daily runs default to 26 hours."""
        own = instrument.signals or {}
        hours = own.get(f"valid_hours_{kind}") or self.settings.get(f"signals.valid_hours_{kind}")
        if not hours:
            hours = 26 if kind == "daily" else (own.get("valid_hours") or self.settings.get("signals.valid_hours") or 8)
        return as_of + timedelta(hours=float(hours))

    def _write_top_down(self, instrument, kind: str, as_of: datetime, outcome, attention, max_seen) -> str:
        s = outcome.signals
        run = SignalRun(
            as_of=as_of, instrument=instrument.code, kind=kind, mode=self.mode, model_id=outcome.model_id,
            prompt_version=outcome.prompt_version, valid_until=self._valid_until(instrument, kind, as_of),
            signals=[HorizonSignal(h, s[f"bias_{h}"], s[f"conviction_{h}"]) for h in HORIZONS],
            # Never clipped to as_of: a later input must fail the store's look-ahead check.
            max_input_seen_at=max_seen, regime=s.get("regime"),
            event_risk=s.get("event_risk"), novelty=s.get("novelty"), attention_z=attention,
            dispersion=s.get("dispersion"), rationale=str(outcome.main.get("rationale") or "")[:4000],
            extra={"run_label": self.run_label, "samples": len(outcome.samples),
                   "served_models": outcome.served_models, "spread": {k: v for k, v in s.items() if k.endswith("_spread")},
                   "thread_scores": outcome.main.get("thread_scores") or [],
                   "evidence_event_ids": outcome.evidence_event_ids,
                   "watch_next": outcome.main.get("watch_next") or [], "synth_run_id": outcome.synth_run_id},
        )
        return self.signals.write_run(run, now=self._now())

    def _write_bottom_up(self, instrument, as_of: datetime, values: dict, attention, max_seen) -> str:
        run = SignalRun(
            as_of=as_of, instrument=instrument.code, kind="bottom_up", mode=self.mode,
            model_id=f"code:{BOTTOM_UP_VERSION}",
            prompt_version=f"{self.models.extract_model}/{self.extractor_prompt_version()}",
            valid_until=self._valid_until(instrument, "bottom_up", as_of),
            signals=[HorizonSignal(h, values[h]["score"], values[h]["conviction"]) for h in HORIZONS],
            max_input_seen_at=max_seen, attention_z=attention,
            extra={"run_label": self.run_label, "events_used": values["events_used"], "scale": values["scale"],
                   "net": {h: values[h]["net"] for h in HORIZONS}},
        )
        return self.signals.write_run(run, now=self._now())

    def export(self) -> None:
        targets = [self.paths.signals_csv] + [Path(p) for p in self.settings.get("signals.export_paths", []) or []]
        for target in targets:
            try:
                self.signals.export_csv(target, mode="live")
            except OSError as exc:
                logger.warning("signal export to %s failed: %s", target, exc)


def _minutes(delta: timedelta) -> str:
    return f"{max(delta.total_seconds(), 0) / 60:.0f} min"


def _market_line(market: dict) -> str:
    if not market or market.get("price") is None:
        return "no market data"
    returns = market.get("return_pct") or {}
    return (f"price {market['price']}, 1d {returns.get('1d')}%, 1w {returns.get('1w')}%, "
            f"1m {returns.get('1m')}%")
