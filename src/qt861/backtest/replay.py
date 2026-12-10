"""Replays: the live pipeline run over history, one decision after another (plan, stage 4).

A replay differs from the live run only in what the plan requires:

* models: a clean-window replay uses older models whose training data ends before the
  replayed period (settings ``replay.clean_window``); a full-history replay uses the
  current models and is marked as contaminated (an upper bound only);
* no server-side fallbacks (a newer fallback model would bring hindsight), no thread
  seeds (the pipeline finds its own themes), no web access (the pipeline has none);
* its own run label in the research database and its own signal table under
  ``<data>/replays/<label>/``, so live rows are never mixed with replayed ones;
* extraction of the whole window first, through the Batches API at half price.

Decisions already frozen are skipped, so an interrupted replay continues where it
stopped when started again with the same label.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path

from ..ai.endpoint import Endpoint
from ..ai.extract import Extractor, ExtractStats
from ..ai.models import clean_after, model_info
from ..ai.pipeline import ModelPlan, Pipeline
from ..ai.prompts import load_prompt
from ..clock import UTC, to_iso, utc_now
from ..config import Paths, Settings, load_watchlist
from ..store.news_db import ItemVersion, NewsStore
from ..store.research_db import ResearchStore
from ..store.signals import SignalStore

logger = logging.getLogger(__name__)

LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,40}$")
KINDS = ("rolling", "daily")

#: The prompts a replay uses; their versions and full text go in its manifest.
PROMPT_NAMES = ("extract", "threads", "synth", "rebuild")

#: Usage per decision for the cost estimate (plan: "估算假设"), tokens.
USAGE = {
    "rolling": {"input": 40_000, "output": 6_000, "sample_output": 2_000},
    "daily": {"input": 80_000, "output": 15_000, "sample_output": 3_000},
    "threads": {"input": 12_000, "output": 3_000},
    "rebuild": {"input": 30_000, "output": 8_000},
}


class ReplayError(RuntimeError):
    pass


@dataclass
class ReplaySpec:
    label: str
    start: datetime
    end: datetime
    kinds: tuple[str, ...] = ("daily",)
    #: "clean": the older models of ``replay.clean_window``; "live": the current models.
    model_set: str = "clean"
    exclude_sources: tuple[str, ...] = ()
    #: "all": every watched X account; "added": only accounts on the list at decision time.
    x_accounts: str = "all"
    warmup_days: int = 14
    batch: bool = True
    budget_usd: float | None = None
    allow_contaminated: bool = False

    @property
    def run_label(self) -> str:
        return f"replay:{self.label}"

    def validate(self) -> None:
        if not LABEL_RE.match(self.label):
            raise ReplayError("label: lower-case letters, digits, '.', '_' or '-', up to 41 characters")
        if self.end <= self.start:
            raise ReplayError("end must be after start")
        unknown = set(self.kinds) - set(KINDS)
        if unknown or not self.kinds:
            raise ReplayError(f"kinds must be among {KINDS}")
        if self.model_set not in ("clean", "live"):
            raise ReplayError("model set must be 'clean' or 'live'")
        if self.x_accounts not in ("all", "added"):
            raise ReplayError("x accounts must be 'all' or 'added'")


def replay_dir(paths: Paths, label: str) -> Path:
    return paths.root / "replays" / label


def decision_times(start: datetime, end: datetime, kinds: Sequence[str], *, daily_at: time = time(0, 10),
                   every_hours: int = 4) -> list[tuple[datetime, str]]:
    """The decision times a live run would have had in ``[start, end]``, in order."""
    out: list[tuple[datetime, str]] = []
    if "rolling" in kinds:
        moment = start.replace(minute=0, second=0, microsecond=0)
        moment = moment.replace(hour=moment.hour - moment.hour % every_hours)
        if moment < start:
            moment += timedelta(hours=every_hours)
        while moment <= end:
            out.append((moment, "rolling"))
            moment += timedelta(hours=every_hours)
    if "daily" in kinds:
        day = start.date()
        while day <= end.date():
            moment = datetime.combine(day, daily_at, tzinfo=UTC)
            if start <= moment <= end:
                out.append((moment, "daily"))
            day += timedelta(days=1)
    order = {"rolling": 0, "daily": 1}
    return sorted(out, key=lambda pair: (pair[0], order[pair[1]]))


def watchlist_filter(collect_config, config_dir: Path) -> Callable[[ItemVersion, datetime], bool]:
    """Keep an X post only if its account was on the watch list at the decision date."""
    added: dict[str, dict[str, date]] = {}
    for source in collect_config.sources:
        if source.kind != "x" or not source.options.get("watchlist"):
            continue
        path = Path(source.options["watchlist"])
        if not path.is_absolute():
            path = config_dir / path
        added[source.id] = {a.username.lower(): date.fromisoformat(a.added) for a in load_watchlist(path)}

    def allow(item: ItemVersion, as_of: datetime) -> bool:
        table = added.get(item.source_id)
        if table is None:
            return True
        joined = table.get((item.author or "").lower())
        return joined is not None and joined <= as_of.date()

    return allow


def _git_commit() -> str | None:
    """The code's commit, with ``-dirty`` when files differ from it (then the commit alone
    does not say which code ran)."""
    here = Path(__file__).resolve().parent
    try:
        found = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5,
                               cwd=here)
        commit = found.stdout.strip() or None
        if commit is None:
            return None
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                                text=True, timeout=10, cwd=here)
        return commit + ("-dirty" if status.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass
class ReplayOutcome:
    decisions: int = 0
    done: int = 0
    skipped: int = 0
    failed: int = 0
    cost_usd: float = 0.0
    extraction: ExtractStats | None = None
    stopped: str | None = None
    errors: list[str] = field(default_factory=list)

    def describe(self) -> str:
        text = (f"{self.decisions} decision(s): {self.done} done, {self.skipped} already done, {self.failed} failed; "
                f"model cost {self.cost_usd:.2f} USD")
        if self.stopped:
            text += f"; stopped: {self.stopped}"
        return text


class Replay:
    def __init__(self, *, paths: Paths, settings: Settings, instruments: Sequence, spec: ReplaySpec,
                 collect_config=None, config_dir: Path | None = None, transport=None,
                 now: Callable[[], datetime] = utc_now) -> None:
        spec.validate()
        self.paths = paths
        self.settings = settings
        self.instruments = [i for i in instruments if i.enabled]
        self.spec = spec
        self.collect_config = collect_config
        self.config_dir = config_dir
        self.transport = transport
        self._now = now
        self.models = ModelPlan.clean_window(settings) if spec.model_set == "clean" else ModelPlan.live(settings)
        for model in self.models.models():
            model_info(model)  # unknown models fail here, before any spending
        if transport is None:
            # A model sent to another provider's endpoint could be answered by another model.
            refusal = Endpoint.from_env().refusal(self.models.models())
            if refusal:
                raise ReplayError(f"cannot replay with {', '.join(sorted(self.models.models()))}: {refusal}")
        self.clean_after = clean_after(*self.models.models())
        self.folder = replay_dir(paths, spec.label)
        self.backfill_delay = timedelta(minutes=float(settings.get("replay.backfill_delay_minutes", 15)))

    # ---------------------------------------------------------------- checks

    @property
    def contaminated(self) -> bool:
        return self.spec.start.date() <= self.clean_after

    def check_window(self) -> None:
        if self.contaminated and not self.spec.allow_contaminated:
            raise ReplayError(
                f"the models' training data runs to {self.clean_after}; a replay from {self.spec.start.date()} "
                "would read news the models may remember. Start after that date (clean window) or pass "
                "--allow-contaminated for a full-history replay, which only gives an upper bound.")

    def decisions(self) -> list[tuple[datetime, str]]:
        daily_at = time.fromisoformat(str(self.settings.get("schedule.daily_at_utc", "00:10")))
        every = int(self.settings.get("schedule.rolling_every_hours", 4))
        return decision_times(self.spec.start, self.spec.end, self.spec.kinds, daily_at=daily_at, every_hours=every)

    # -------------------------------------------------------------- estimate

    def _extractor(self, news: NewsStore, research: ResearchStore, llm) -> Extractor:
        return Extractor(news, research, llm, self.instruments, model=self.models.extract_model,
                         effort=self.models.extract_effort, thinking_off=self.models.extract_thinking_off,
                         backfill_delay=self.backfill_delay, exclude_sources=self.spec.exclude_sources,
                         credibility_caps=self.settings.get("ai.credibility_caps"), now=self._now)

    def estimate(self) -> dict:
        """Model cost of the whole replay before anything is spent (USD)."""
        with NewsStore(self.paths.news_db) as news, ResearchStore(self.paths.research_db) as research:
            extractor = self._extractor(news, research, None)
            items = extractor.items_in_window(self.spec.start - timedelta(days=self.spec.warmup_days), self.spec.end)
            todo = [item for item, _ in extractor.select(items, ExtractStats())]
        from ..ai.cli import estimate_extraction

        extraction = estimate_extraction(todo, len(load_prompt("extract").text), self.models.extract_model,
                                         batch=self.spec.batch, effort=self.models.extract_effort,
                                         thinking_off=self.models.extract_thinking_off)
        counts = {kind: 0 for kind in KINDS}
        rebuilds = 0
        weekday = int(self.settings.get("ai.rebuild_weekday", 6))
        for moment, kind in self.decisions():
            counts[kind] += 1
            rebuilds += int(kind == "daily" and moment.weekday() == weekday)
        per_kind = {}
        threads = model_info(self.models.threads_model)
        for kind, n in counts.items():
            if not n:
                continue
            usage = USAGE[kind]
            info = model_info(self.models.rolling_model if kind == "rolling" else self.models.daily_model)
            # The main call writes the context to the prompt cache (1.25 x); the samples send
            # the same system, context and schema after it, so they read it.
            main = info.cost(0, usage["output"], cache_write=usage["input"])
            samples = (self.models.samples - 1) * info.cost(0, usage["sample_output"], cache_read=usage["input"])
            thread = threads.cost(USAGE["threads"]["input"], USAGE["threads"]["output"])
            per_kind[kind] = {"decisions": n, "per_decision_usd": round(main + samples + thread, 3),
                              "total_usd": round(n * (main + samples + thread), 2)}
        rebuild_cost = rebuilds * model_info(self.models.daily_model).cost(USAGE["rebuild"]["input"],
                                                                           USAGE["rebuild"]["output"])
        n_instruments = max(len(self.instruments), 1)
        total = extraction["cost_usd"] + n_instruments * (sum(v["total_usd"] for v in per_kind.values()) + rebuild_cost)
        return {"extraction": extraction, "decisions": per_kind, "rebuilds": rebuilds,
                "rebuild_usd": round(rebuild_cost, 2), "instruments": n_instruments, "total_usd": round(total, 2),
                "models": self._models_dict(), "clean_after": self.clean_after.isoformat(),
                "contaminated": self.contaminated}

    def _models_dict(self) -> dict:
        m = self.models
        return {"extract": m.extract_model, "rolling": m.rolling_model, "daily": m.daily_model,
                "threads": m.threads_model, "samples": m.samples}

    # ------------------------------------------------------------------- run

    def manifest(self, status: str, outcome: ReplayOutcome | None = None) -> dict:
        spec = asdict(self.spec)
        spec["start"], spec["end"] = to_iso(self.spec.start), to_iso(self.spec.end)
        record = {
            **spec, "run_label": self.spec.run_label, "status": status, "updated_at": to_iso(self._now()),
            "models": self._models_dict(),
            "prompt_versions": {name: load_prompt(name).version for name in PROMPT_NAMES},
            # The full text, so a replay can be read and repeated after the files change.
            "prompts": {load_prompt(name).version: load_prompt(name).text for name in PROMPT_NAMES},
            "clean_after": self.clean_after.isoformat(), "contaminated": self.contaminated, "git_commit": _git_commit(),
        }
        if outcome is not None:
            record["outcome"] = {k: v for k, v in asdict(outcome).items() if k != "extraction"}
            if outcome.extraction is not None:
                record["outcome"]["extraction"] = outcome.extraction.describe()
        return record

    def _write_manifest(self, record: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / "manifest.json"
        if path.is_file():
            old = json.loads(path.read_text(encoding="utf-8"))
            record["created_at"] = old.get("created_at", record["updated_at"])
        else:
            record["created_at"] = record["updated_at"]
        temp = path.with_name("manifest.json.tmp")
        temp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        temp.replace(path)

    def run(self, *, progress: Callable[[str], None] = print, sleep=None) -> ReplayOutcome:
        from ..ai.cli import make_client

        self.check_window()
        outcome = ReplayOutcome()
        self._write_manifest(self.manifest("running"))
        news = NewsStore(self.paths.news_db)
        research = ResearchStore(self.paths.research_db)
        signals = SignalStore(self.folder / "signals.db")
        try:
            llm = make_client(research, self.settings, run_label=self.spec.run_label, live=False,
                              transport=self.transport, budget_usd=self.spec.budget_usd)
            warm_start = self.spec.start - timedelta(days=self.spec.warmup_days)
            progress(f"extracting the news visible from {warm_start:%Y-%m-%d} to {self.spec.end:%Y-%m-%d} "
                     f"with {self.models.extract_model}{' (batch)' if self.spec.batch else ''} ...")
            extract_args = {"sleep": sleep} if sleep is not None else {}
            outcome.extraction = self._extractor(news, research, llm).run_window(
                warm_start, self.spec.end, batch=self.spec.batch, **extract_args)
            progress(outcome.extraction.describe())
            item_filter = None
            if self.spec.x_accounts == "added" and self.collect_config is not None:
                item_filter = watchlist_filter(self.collect_config, self.config_dir or Path("."))
            pipeline = Pipeline(paths=self.paths, settings=self.settings, instruments=self.instruments, news=news,
                                research=research, signals=signals, llm=llm, run_label=self.spec.run_label,
                                mode="replay", models=self.models, seed_threads=False,
                                exclude_sources=self.spec.exclude_sources, item_filter=item_filter,
                                backfill_delay=self.backfill_delay, now=self._now)
            for instrument in self.instruments:
                name = f"clustered:{self.spec.run_label}:{instrument.code}"
                if research.get_cursor(name) is None:
                    # The first pass clusters from the start of the warm-up period.
                    research.set_cursor(name, to_iso(warm_start + timedelta(days=1)), self._now())
            decisions = self.decisions()
            outcome.decisions = len(decisions)
            for index, (as_of, kind) in enumerate(decisions, 1):
                results = pipeline.cycle(kind, as_of, extract=False)
                for result in results:
                    outcome.cost_usd += result.cost_usd
                    if result.skipped:
                        outcome.skipped += 1
                    elif result.ok:
                        outcome.done += 1
                    else:
                        outcome.failed += 1
                        outcome.errors.append(f"{to_iso(as_of)} {kind}: {result.error}"[:300])
                    progress(f"[{index}/{len(decisions)}] {result.describe()}")
                if self.spec.budget_usd is not None and llm.spent_usd >= self.spec.budget_usd:
                    outcome.stopped = f"budget of {self.spec.budget_usd:.2f} USD reached at {to_iso(as_of)}"
                    break
                if index % 10 == 0:
                    self._write_manifest(self.manifest("running", outcome))
            count = signals.export_csv(self.folder / "signals.csv", mode="replay")
            progress(f"{count} signal rows -> {self.folder / 'signals.csv'}")
        finally:
            news.close()
            research.close()
            signals.close()
        status = "stopped" if outcome.stopped else ("done" if not outcome.failed else "done_with_failures")
        self._write_manifest(self.manifest(status, outcome))
        return outcome


def list_replays(paths: Paths) -> list[dict]:
    root = paths.root / "replays"
    out = []
    if not root.is_dir():
        return out
    for folder in sorted(root.iterdir()):
        path = folder / "manifest.json"
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            record["folder"] = str(folder)
            out.append(record)
    return out
