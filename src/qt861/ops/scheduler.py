"""The all-in-one scheduler for the always-on machine (``qt861 run``).

Work is split into lanes, one thread each, so that slow work never delays fast work:

* ``news``    the news collector, every source on its own interval (first-seen times are
              the evidence the whole system rests on, so nothing else may hold it up);
* ``market``  exchange bars every minute, derivatives every five minutes;
* ``imports`` files from the MT5 agent (calendar, broker bars) and FRED/CFTC downloads;
* ``ai``      extraction every ten minutes, the 4-hour and daily decisions on their slots.

Each job opens its own database connections, logs its result, and one failing job never
stops the others. ``<data>/status/run.json`` shows every job's last run for monitoring.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from pathlib import Path

from ..clock import to_iso, utc_now
from ..collect.http import redact

logger = logging.getLogger("qt861.run")

#: A slot is still run after a restart if it is at most this old (a live signal must be
#: written within an hour of its decision time).
CATCH_UP = timedelta(minutes=50)


class JobFailed(RuntimeError):
    """A job that ran and found a failure it can name (a source down, an import or a
    decision that failed): logged in one line. Unexpected errors keep their traceback;
    a feed that stays blocked must not fill the log with one every minute."""


def next_aligned(after: datetime, every: timedelta, offset: timedelta = timedelta(0)) -> datetime:
    """The first ``k * every + offset`` (from midnight UTC) strictly after ``after``."""
    midnight = after.replace(hour=0, minute=0, second=0, microsecond=0)
    elapsed = after - midnight - offset
    steps = int(elapsed // every) + 1
    return midnight + offset + steps * every


def last_aligned(at: datetime, every: timedelta, offset: timedelta = timedelta(0)) -> datetime:
    """The latest ``k * every + offset`` at or before ``at``."""
    following = next_aligned(at, every, offset)
    return following - every


@dataclass
class Job:
    name: str
    lane: str
    #: Called with the job's due time (for slot jobs: the decision time); returns a summary.
    fn: Callable[[datetime], str | None]
    every: timedelta
    #: Slot jobs run at fixed times of day (``every`` apart from ``offset`` after midnight).
    slot: bool = False
    offset: timedelta = timedelta(0)
    #: Slot jobs start this long after their slot (bars and news need a moment to land).
    delay: timedelta = timedelta(0)
    #: For slot jobs: has this slot already been done (e.g. by a run before a restart)?
    done: Callable[[datetime], bool] | None = None

    def first_due(self, now: datetime) -> datetime:
        if not self.slot:
            return now
        previous = last_aligned(now, self.every, self.offset)
        if now - previous <= CATCH_UP and not (self.done and self.done(previous)):
            return previous
        return next_aligned(now, self.every, self.offset)

    def next_due(self, last_due: datetime, now: datetime) -> datetime:
        if not self.slot:
            return max(last_due + self.every, now)
        return next_aligned(max(last_due, now - self.delay), self.every, self.offset)

    def start_time(self, due: datetime) -> datetime:
        return due + self.delay if self.slot else due


@dataclass
class JobStatus:
    runs: int = 0
    failures: int = 0
    last_start: str | None = None
    last_end: str | None = None
    last_ok: bool | None = None
    last_summary: str | None = None
    last_error: str | None = None
    next_due: str | None = None


class StatusFile:
    """``run.json``: one entry per job, rewritten after every run (thread-safe)."""

    def __init__(self, path: Path | None, now: Callable[[], datetime] = utc_now) -> None:
        self.path = path
        self._now = now
        self._lock = threading.Lock()
        self.jobs: dict[str, JobStatus] = {}
        self.started_at = to_iso(now())

    def update(self, name: str, **fields) -> None:
        with self._lock:
            status = self.jobs.setdefault(name, JobStatus())
            for key, value in fields.items():
                setattr(status, key, value)
            self._write()

    def _write(self) -> None:
        if self.path is None:
            return
        payload = {"pid": os.getpid(), "started_at": self.started_at, "updated_at": to_iso(self._now()),
                   "jobs": {name: status.__dict__ for name, status in sorted(self.jobs.items())}}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_name(self.path.name + ".tmp")
            temp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(temp, self.path)
        except OSError as exc:  # a locked file on Windows must not stop the scheduler
            logger.warning("status file not written: %s", exc)


class Lane(threading.Thread):
    """Runs its jobs one at a time, each when it is due."""

    def __init__(self, name: str, jobs: Sequence[Job], stop: threading.Event, status: StatusFile, *,
                 now: Callable[[], datetime] = utc_now, max_wait: float = 30.0) -> None:
        super().__init__(name=f"lane-{name}", daemon=True)
        self.lane = name
        self.jobs = list(jobs)
        self.stop = stop
        self.status = status
        self._now = now
        self.max_wait = max_wait
        self.due: dict[str, datetime] = {}

    def run(self) -> None:
        now = self._now()
        for job in self.jobs:
            self.due[job.name] = job.first_due(now)
            self.status.update(job.name, next_due=to_iso(job.start_time(self.due[job.name])))
        while not self.stop.is_set():
            self.step()

    def step(self) -> Job | None:
        """Run the job that is due next, or wait for it (at most ``max_wait`` seconds)."""
        if not self.jobs:
            self.stop.wait(self.max_wait)
            return None
        job = min(self.jobs, key=lambda j: j.start_time(self.due[j.name]))
        wait = (job.start_time(self.due[job.name]) - self._now()).total_seconds()
        if wait > 0:
            self.stop.wait(min(wait, self.max_wait))
            return None
        self.run_job(job)
        return job

    def run_job(self, job: Job) -> None:
        due = self.due[job.name]
        started = self._now()
        self.status.update(job.name, last_start=to_iso(started))
        try:
            summary = job.fn(due)
            ok, error = True, None
            logger.info("%s: %s", job.name, summary or "done")
        except JobFailed as exc:
            ok, summary, error = False, None, redact(str(exc))[:500]
            logger.error("%s failed: %s", job.name, error)
        except Exception as exc:  # one job failing never stops the lane
            # Error text goes to the log, status/run.json and the backups: no keys in it.
            ok, summary, error = False, None, redact(f"{type(exc).__name__}: {exc}")[:500]
            logger.error("%s failed\n%s", job.name, redact(traceback.format_exc()).rstrip())
        self.due[job.name] = job.next_due(due, self._now())
        status = self.status.jobs.get(job.name) or JobStatus()
        self.status.update(job.name, runs=status.runs + 1, failures=status.failures + (0 if ok else 1),
                           last_end=to_iso(self._now()), last_ok=ok, last_summary=(summary or "")[:500] or None,
                           last_error=error, next_due=to_iso(job.start_time(self.due[job.name])))


# ------------------------------------------------------------------------ jobs


@dataclass
class Plan:
    """Which lanes run; built from ``settings.yaml`` ``schedule``."""

    news: bool = True
    market: bool = True
    imports: bool = True
    ai: bool = True
    model: bool = True
    #: Decisions are test decisions (``run --once``): run label ``check``, signals in
    #: ``<data>/check``, never the live table.
    check: bool = False
    jobs: list[Job] = field(default_factory=list)


def build_jobs(ctx, plan: Plan) -> list[Job]:
    """The jobs of every lane except ``news`` (which runs the collector's own loop)."""
    settings = ctx.settings
    get = settings.get
    jobs: list[Job] = []
    instruments = [i for i in ctx.instruments().values() if i.enabled]

    if plan.market:
        from ..market.cli import _http
        from ..market.live import LiveSync

        def market(derivatives: bool):
            def run(_due: datetime) -> str:
                sync = LiveSync(_http(ctx, retries=2), ctx.paths.market, settings)
                results = []
                for instrument in instruments:
                    results += sync.sync_instrument(instrument, derivatives=derivatives, references=not derivatives)
                return _sync_summary(results)
            return run

        jobs.append(Job("market_sync", "market", market(False),
                        timedelta(minutes=float(get("schedule.market_sync_every_minutes", 1)))))
        jobs.append(Job("derivatives_sync", "market", market(True),
                        timedelta(minutes=float(get("schedule.derivatives_sync_every_minutes", 5)))))

    if plan.imports:
        def calendar(_due: datetime) -> str:
            from ..macro.calendar import import_folder
            from ..market.broker import ServerClock

            folder = ctx.paths.imports / "calendar"
            if not folder.is_dir() or not any(folder.glob("*.csv")):
                return "no calendar files"
            report = import_folder(folder, ctx.paths.macro, ServerClock(get("broker.server_tz", "ny_close")),
                                   market_dir=ctx.paths.market, broker_folder=ctx.paths.imports / "broker",
                                   broker=get("broker.name", "mt5"), live=True, archive=True)
            if report.failed and not report.files:
                raise JobFailed(report.describe()[:500])
            return report.describe()

        def broker(_due: datetime) -> str:
            from ..market.broker import ServerClock, import_folder

            folder = ctx.paths.imports / "broker"
            if not folder.is_dir() or not any(folder.iterdir()):
                return "no broker files"
            report = import_folder(folder, ctx.paths.market, ServerClock(get("broker.server_tz", "ny_close")),
                                   archive=True, broker=get("broker.name", "mt5"))
            return report.describe()

        def fred(_due: datetime) -> str:
            from ..collect.base import FetchError
            from ..macro.fred import update_series

            if not os.environ.get("FRED_API_KEY"):
                return "skipped: FRED_API_KEY is not set"
            http = ctx.http()
            series = sorted({s for i in instruments for s in i.fred_series})
            failed = []
            for series_id in series:
                try:
                    update_series(http, ctx.paths.macro, series_id)
                except Exception as exc:  # report and continue with the next series
                    if isinstance(exc, FetchError):
                        logger.warning("fred %s failed: %s", series_id, exc)
                    else:
                        logger.exception("fred %s failed", series_id)
                    failed.append(f"{series_id} ({_brief(str(exc))})")
            text = f"{len(series) - len(failed)}/{len(series)} series updated"
            if failed:
                raise JobFailed(f"failed: {', '.join(failed)}; {text}")
            return text

        def cftc(_due: datetime) -> str:
            from ..macro.cftc import DEFAULT_DATASET, fetch_reports, save_reports

            http = ctx.http()
            rows = 0
            for instrument in instruments:
                frame = fetch_reports(http, instrument.cftc.get("name_like") or instrument.code,
                                      dataset=get("macro.cftc_dataset", DEFAULT_DATASET))
                save_reports(ctx.paths.macro, instrument.code, frame, seen_at=utc_now())
                rows += len(frame)
            return f"{rows} rows"

        def backup_job(_due: datetime) -> str:
            from .backup import backup

            return f"written to {backup(ctx.paths, Path(get('backup.folder')), keep=int(get('backup.keep', 7)))}"

        if get("backup.folder"):
            at = time.fromisoformat(str(get("backup.at_utc", "01:00")))
            jobs.append(Job("backup", "imports", backup_job, timedelta(days=1), slot=True,
                            offset=timedelta(hours=at.hour, minutes=at.minute)))
        every = timedelta(minutes=float(get("schedule.calendar_import_every_minutes", 10)))
        jobs.append(Job("calendar_import", "imports", calendar, every))
        jobs.append(Job("broker_import", "imports", broker, every))
        macro_every = timedelta(hours=float(get("schedule.macro_every_hours", 6)))
        jobs.append(Job("fred", "imports", fred, macro_every))
        jobs.append(Job("cftc", "imports", cftc, macro_every))

    if plan.news:
        x_sources = [s for s in ctx.collect_config().enabled_sources() if s.kind == "x"]

        x_every = timedelta(days=float(get("schedule.x_accounts_every_days", 7)))

        def x_accounts(_due: datetime) -> str:
            """Weekly: a renamed account silently drops out of ``from:`` queries."""
            from ..collect.x_api import (
                check_accounts,
                last_account_check,
                load_account_ids,
                save_account_ids,
            )
            from ..config import load_watchlist

            # Lookups are billed: a restart of the scheduler does not check again.
            last = last_account_check(ctx.paths.news_db.parent)
            if last is not None and utc_now() - last < x_every - timedelta(hours=1):
                return f"checked {to_iso(last)}; next after {to_iso(last + x_every)}"
            config = ctx.collect_config()
            lines = []
            for source in x_sources:
                token = os.environ.get(str(source.options.get("token_env", "X_BEARER_TOKEN")))
                if not token:
                    lines.append(f"{source.id}: skipped, no token")
                    continue
                accounts = load_watchlist(config.base_dir / source.options["watchlist"])
                news_dir = ctx.paths.news_db.parent
                check = check_accounts(ctx.http(), token, [a.username for a in accounts], load_account_ids(news_dir))
                save_account_ids(news_dir, check, utc_now())
                if check.missing:
                    logger.warning("X watch list %s: %s; fix config/watchlists", source.id, check.describe())
                lines.append(f"{source.id}: {check.describe()}")
            return "; ".join(lines)

        if x_sources:
            # Polled hourly; the check itself runs once per x_accounts_every_days.
            jobs.append(Job("x_accounts", "imports", x_accounts, timedelta(hours=1)))

    if plan.ai:
        from ..ai.cli import live_pipeline

        def extract(_due: datetime) -> str:
            with live_pipeline(ctx) as pipeline:
                return pipeline.extract_pending().describe()

        def decide(kind: str):
            def run(due: datetime) -> str:
                with live_pipeline(ctx, use_model=plan.model, check=plan.check) as pipeline:
                    results = pipeline.cycle(kind, due, extract=plan.model)
                failed = [r for r in results if not r.ok]
                text = "; ".join(r.describe() for r in results)
                if failed:
                    raise JobFailed(text[:500])
                return text
            return run

        def done(kind: str):
            def check(due: datetime) -> bool:
                with ctx.signal_store() as store:
                    return all(store.has_run(i.code, kind, due, "live") for i in instruments)
            return check

        if plan.model:
            jobs.append(Job("extract", "ai", extract,
                            timedelta(minutes=float(get("schedule.extract_every_minutes", 10)))))
        delay = timedelta(minutes=float(get("schedule.decision_delay_minutes", 2)))
        jobs.append(Job("rolling", "ai", decide("rolling"),
                        timedelta(hours=float(get("schedule.rolling_every_hours", 4))), slot=True, delay=delay,
                        done=done("rolling")))
        if plan.model:
            daily_at = time.fromisoformat(str(get("schedule.daily_at_utc", "00:10")))
            jobs.append(Job("daily", "ai", decide("daily"), timedelta(days=1), slot=True,
                            offset=timedelta(hours=daily_at.hour, minutes=daily_at.minute), delay=delay,
                            done=done("daily")))
    return jobs


def run_all(ctx, plan: Plan, *, stop: threading.Event | None = None, status_path: Path | None = None,
            once: bool = False) -> int:
    """Start every lane and wait until stopped (Ctrl+C). ``once`` runs each job one time."""
    stop = stop or threading.Event()
    status = StatusFile(status_path)
    if once:
        # Decisions taken at the current minute are tests: they must never become live rows.
        plan.check = True
    jobs = build_jobs(ctx, plan)
    if once:
        # Every job one time, now; the news sources first, so that extraction and the
        # decisions see what they brought.
        if plan.news:
            jobs.insert(0, Job("news", "news", _news_once(ctx), timedelta(minutes=5)))
        failures = 0
        for job in jobs:
            lane = Lane(job.lane, [job], stop, status)
            lane.due[job.name] = utc_now().replace(second=0, microsecond=0)
            lane.run_job(job)
            failures += int(not status.jobs[job.name].last_ok)
        return 1 if failures else 0
    lanes: dict[str, list[Job]] = {}
    for job in jobs:
        lanes.setdefault(job.lane, []).append(job)
    threads: list[threading.Thread] = [Lane(name, lane_jobs, stop, status) for name, lane_jobs in lanes.items()]
    if plan.news:
        threads.append(threading.Thread(target=_news_lane, args=(ctx, stop, status), name="lane-news", daemon=True))
    for thread in threads:
        thread.start()
    logger.info("running lanes: %s", ", ".join(t.name for t in threads))
    crashed = False
    try:
        while not stop.is_set():
            stop.wait(1.0)
            for thread in threads:
                if not thread.is_alive() and not stop.is_set():
                    # Exit non-zero so the restart loop (scripts/windows) logs it and starts again.
                    logger.error("%s stopped unexpectedly; stopping", thread.name)
                    crashed = True
                    stop.set()
    except KeyboardInterrupt:
        logger.info("stopping (Ctrl+C) ...")
        stop.set()
    for thread in threads:
        thread.join(timeout=60)
    return 1 if crashed else 0


def _brief(error: str) -> str:
    """The HTTP status of a failure if it has one, else the start of its text."""
    match = re.search(r"HTTP \d{3}", error)
    return match.group(0) if match else " ".join(error.split())[:80]


def _sync_summary(results) -> str:
    """Summary of one market sync run. Any series that failed fails the job, so that
    ``qt861 status`` shows it: a source that stays down (the price feed blocked in one
    region, say) must not hide behind the series that still work."""
    failed = [r for r in results if r.error]
    text = f"{len(results) - len(failed)}/{len(results)} series updated"
    notes = [f"{r.series}: {r.note}" for r in results if r.note and not r.error]
    if notes:
        text += "; " + "; ".join(notes)
    if failed:
        names = ", ".join(f"{r.series} ({_brief(r.error)})" for r in failed)
        raise JobFailed(f"failed: {names}; {text}")
    return text


def _news_once(ctx) -> Callable[[datetime], str]:
    """``run --once``: every news source fetched one time and stored, as ``collect once``."""

    def run(_due: datetime) -> str:
        from ..collect.runner import Runner, build_collectors

        config = ctx.collect_config()
        with ctx.news_store() as store:
            outcomes = Runner(store, build_collectors(config, ctx.http())).run_once(force=True)
        failed = [o for o in outcomes if not o.ok]
        text = (f"{len(outcomes) - len(failed)}/{len(outcomes)} sources ok, "
                f"{sum(o.stats.n_new for o in outcomes)} new items")
        if failed:
            names = ", ".join(f"{o.source_id} ({_brief(o.error or '')})" for o in failed)
            raise JobFailed(f"failed: {names}; {text}")
        return text

    return run


def _news_lane(ctx, stop: threading.Event, status: StatusFile) -> None:
    from ..collect.runner import Runner, build_collectors

    config = ctx.collect_config()
    with ctx.news_store() as store:
        runner = Runner(store, build_collectors(config, ctx.http()))
        status.update("news", last_start=to_iso(utc_now()), last_summary=f"{len(runner.collectors)} source(s)")
        runner.run_forever(tick_seconds=5.0, stop=stop.is_set)


__all__ = ["CATCH_UP", "Job", "JobFailed", "Lane", "Plan", "StatusFile", "build_jobs", "last_aligned", "next_aligned",
           "run_all"]
