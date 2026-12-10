"""``qt861 ai ...``: extraction, one pipeline cycle, and views of what the AI keeps.

Every command reads the live run (run label ``live``) unless ``--label`` names a replay.

``ai cycle`` is a test decision unless ``--live`` is given: it runs under the run label
``check`` and writes its signals to ``<data>/check/signals.db``, so trying the pipeline
never adds rows to the frozen live table or to the CSV the EA reads.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta

from ..clock import to_iso, utc_now

LIVE = "live"
CHECK = "check"


def make_client(research, settings, *, run_label: str, live: bool, transport=None, budget_usd=None,
                endpoint=None):
    """The model client. Fallbacks only in live runs (``ai.live_fallbacks``), never in replays.
    The endpoint comes from the environment (:mod:`qt861.ai.endpoint`) unless given."""
    from .endpoint import Endpoint
    from .llm import AnthropicTransport, LLMClient

    endpoint = endpoint or Endpoint.from_env()
    if transport is None:
        transport = AnthropicTransport(max_retries=int(settings.get("ai.max_retries", 4)), endpoint=endpoint)
    return LLMClient(research, run_label=run_label, transport=transport,
                     allow_fallbacks=live and bool(settings.get("ai.live_fallbacks", True)),
                     budget_usd=budget_usd, endpoint=endpoint)


@contextmanager
def live_pipeline(ctx, *, use_model: bool = True, transport=None, check: bool = False) -> Iterator:
    """The live pipeline; with ``check`` a test copy of it (run label ``check``, its own
    signal database and briefing folder under ``<data>/check``, nothing exported)."""
    from ..store.research_db import ResearchStore
    from ..store.signals import SignalStore
    from .pipeline import ModelPlan, Pipeline

    settings = ctx.settings
    news = ctx.news_store()
    research = ResearchStore(ctx.paths.research_db)
    signals = SignalStore(ctx.paths.check / "signals.db") if check else ctx.signal_store()
    label = CHECK if check else LIVE
    try:
        llm = make_client(research, settings, run_label=label, live=True, transport=transport) if use_model else None
        yield Pipeline(paths=ctx.paths, settings=settings, instruments=list(ctx.instruments().values()),
                       news=news, research=research, signals=signals, llm=llm, run_label=label,
                       mode="replay" if check else "live", models=ModelPlan.live(settings), seed_threads=True,
                       briefings_dir=ctx.paths.check / "briefings" if check else None, briefing=True)
    finally:
        news.close()
        research.close()
        signals.close()


def latest_slot(kind: str, settings, now: datetime) -> datetime:
    """The newest scheduled decision time of ``kind`` at or before ``now``."""
    from datetime import time

    from ..ops.scheduler import next_aligned

    if kind == "daily":
        at = time.fromisoformat(str(settings.get("schedule.daily_at_utc", "00:10")))
        every, offset = timedelta(days=1), timedelta(hours=at.hour, minutes=at.minute)
    else:
        every, offset = timedelta(hours=float(settings.get("schedule.rolling_every_hours", 4))), timedelta(0)
    return next_aligned(now - every, every, offset)


def _research(ctx):
    from ..store.research_db import ResearchStore

    return ResearchStore(ctx.paths.research_db)


def _at(ctx) -> datetime:
    from ..cli import parse_time

    value = getattr(ctx.args, "at", None)
    return parse_time(value) if value else utc_now()


# ----------------------------------------------------------------- extraction


def estimate_extraction(items, system_chars: int, model: str, *, batch: bool, effort: str | None = None,
                        thinking_off: bool = True) -> dict:
    """Rough cost of extracting ``items`` (see :func:`qt861.ai.extract.estimate_cost`)."""
    from .extract import estimate_cost

    return estimate_cost(items, system_chars, model, batch=batch, effort=effort, thinking_off=thinking_off)


def use_batches(no_batch: bool) -> bool:
    """Batches unless ``--no-batch``, or the endpoint has no Message Batches API."""
    from .endpoint import Endpoint

    endpoint = Endpoint.from_env()
    if not no_batch and not endpoint.supports_batches:
        print(f"{endpoint.host} has no batch API: direct calls at the full price")
        return False
    return not no_batch


def cmd_extract(ctx) -> int:
    from ..cli import parse_time
    from .extract import ExtractStats
    from .prompts import load_prompt

    args = ctx.args
    with live_pipeline(ctx) as pipeline:
        extractor = pipeline.extractor()
        if not args.start:
            stats = extractor.run_pending(max_items=args.max_items)
            print(stats.describe())
            return 1 if stats.failed else 0
        start = parse_time(args.start)
        end = parse_time(args.end) if args.end else utc_now()
        items = extractor.items_in_window(start, end)
        todo = [item for item, _ in extractor.select(items, ExtractStats())]
        batch = use_batches(args.no_batch)
        estimate = estimate_extraction(todo, len(load_prompt("extract").text), extractor.model, batch=batch,
                                       effort=extractor.effort, thinking_off=extractor.thinking_off)
        print(f"{len(items)} item(s) visible in the window, {len(todo)} to extract with {extractor.model}: "
              f"about {estimate['input_tokens']:,} input and {estimate['output_tokens']:,} output tokens, "
              f"{estimate['cost_usd']:.2f} USD{' (batch, half price)' if batch else ''}")
        if not todo:
            return 0
        if not args.yes:
            print("dry run: add --yes to extract")
            return 0
        stats = extractor.run_window(start, end, batch=batch, poll_seconds=args.poll_seconds)
        print(stats.describe())
        return 1 if stats.failed else 0


# ---------------------------------------------------------------------- cycle


def cmd_cycle(ctx) -> int:
    from ..ops.scheduler import CATCH_UP

    args = ctx.args
    if args.live:
        # A live row only at a scheduled decision time, while it can still be written.
        now = utc_now()
        as_of = latest_slot(args.kind, ctx.settings, now)
        if args.at and _at(ctx) != as_of:
            raise SystemExit(f"--live runs the latest scheduled {args.kind} decision ({to_iso(as_of)}); "
                             "drop --at, or leave out --live for a test decision")
        if now - as_of > CATCH_UP:
            raise SystemExit(f"the latest {args.kind} decision time {to_iso(as_of)} is {now - as_of} ago: too late "
                             "for a live row. Leave out --live for a test decision.")
    else:
        as_of = _at(ctx).replace(second=0, microsecond=0)
    if args.live:
        from ..ops.lock import AlreadyRunning, lock_path, single_instance

        try:
            # The scheduler takes the scheduled decisions itself: never both at once.
            with single_instance(lock_path(ctx.paths.root), what="qt861 run (or another ai cycle --live)"), \
                    live_pipeline(ctx, use_model=not args.no_model) as pipeline:
                results = pipeline.cycle(args.kind, as_of, extract=not args.no_extract)
        except AlreadyRunning as exc:
            raise SystemExit(str(exc)) from None
    else:
        with live_pipeline(ctx, use_model=not args.no_model, check=True) as pipeline:
            results = pipeline.cycle(args.kind, as_of, extract=not args.no_extract)
    for result in results:
        print(result.describe())
        if result.briefing:
            print(f"  briefing: {result.briefing}")
    if not args.live:
        print(f"test decision: signals in {ctx.paths.check / 'signals.db'} (qt861 signals show --check); "
              "the live signal table was not touched")
    return 0 if all(r.ok for r in results) else 1


# ---------------------------------------------------------------------- views


def cmd_spend(ctx) -> int:
    since = utc_now() - timedelta(days=ctx.args.days)
    with _research(ctx) as research:
        spend = research.spend(since=since, run_label=ctx.args.label)
    if not spend:
        print("no model calls in this period")
        return 0
    total = 0.0
    print(f"{'purpose:model':<46} {'calls':>6} {'input':>12} {'output':>10} {'USD':>9}")
    for key, row in sorted(spend.items(), key=lambda kv: -(kv[1]["cost"] or 0)):
        cost = row["cost"] or 0.0
        total += cost
        print(f"{key:<46} {row['n']:>6} {row['inp'] or 0:>12,} {row['outp'] or 0:>10,} {cost:>9.3f}")
    print(f"{'total':<46} {'':>6} {'':>12} {'':>10} {total:>9.3f}")
    return 0


def cmd_state(ctx) -> int:
    from .briefing import SECTION_NAMES

    instrument = ctx.instrument(ctx.args.instrument)
    with _research(ctx) as research:
        version = research.state_as_of(ctx.args.label, instrument.code, _at(ctx))
    if version is None:
        print("no state yet")
        return 0
    print(f"{instrument.code} state version {version.version}, as of {to_iso(version.as_of)}, by {version.changed_by}")
    for section, text in version.state.items():
        print(f"\n[{SECTION_NAMES.get(section, section)}]\n{text or '(empty)'}")
    if version.changelog:
        print("\nchanges in this version:")
        for entry in version.changelog:
            print(f"- {entry.get('section')}: {entry.get('reason')}")
    return 0


def cmd_threads(ctx) -> int:
    with _research(ctx) as research:
        threads = research.threads_as_of(ctx.args.label, _at(ctx))
    if not threads:
        print("no threads yet")
        return 0
    for thread in sorted(threads.values(), key=lambda t: (t.status != "active", -t.weight)):
        print(f"{thread.thread_key:<28} {thread.status:<8} stance={thread.stance:+.2f} weight={thread.weight:.2f} "
              f"heat={thread.heat:.2f} v{thread.version} {thread.title}")
        if ctx.args.full and thread.summary:
            print(f"    {thread.summary}")
    return 0


def cmd_events(ctx) -> int:
    from .cluster import Clusterer, importance

    instrument = ctx.instrument(ctx.args.instrument)
    as_of = _at(ctx)
    with _research(ctx) as research:
        events = Clusterer(research, ctx.args.label).events_as_of(
            instrument.code, as_of - timedelta(hours=ctx.args.hours), as_of)
    summaries = sorted((e.summary() for e in events), key=importance, reverse=True)
    for s in summaries[: ctx.args.limit]:
        print(f"{s['first_available_at'][:16]} {s['direction']:+.2f} x{s['strength']:.2f} "
              f"src={s['n_sources']} {s['event_type']:<24} {s['thread_key'] or '-':<20} {s['title'][:90]}")
    print(f"{len(summaries)} event(s)")
    return 0


def cmd_brief(ctx) -> int:
    instrument = ctx.instrument(ctx.args.instrument)
    folder = ctx.paths.briefings / instrument.code
    path = folder / (f"{ctx.args.date}.md" if ctx.args.date else "latest.md")
    if not path.is_file():
        print(f"no briefing at {path}")
        return 1
    print(path.read_text(encoding="utf-8"))
    return 0


def cmd_synth_input(ctx) -> int:
    """Print what a stored synthesis run saw (its full input) for auditing."""
    instrument = ctx.instrument(ctx.args.instrument)
    at = _at(ctx)
    with _research(ctx) as research:
        runs = research.synth_runs(ctx.args.label, instrument.code, at - timedelta(days=ctx.args.days), at,
                                   kind=ctx.args.kind)
    if not runs:
        print("no synthesis runs in this period")
        return 0
    run = runs[-1]
    print(f"{run['run_id']} status={run['status']} model={run['model']}")
    print(run["input_json"] if ctx.args.input else json.dumps(json.loads(run["output_json"] or "{}"),
                                                             ensure_ascii=False, indent=1))
    return 0


def register(groups) -> None:
    ai = groups.add_parser("ai", help="AI pipeline: extraction, cycles, state, threads, briefing").add_subparsers(
        dest="cmd", required=True)
    p = ai.add_parser("extract", help="extract new archive items; with --start, a history window (batch)")
    p.add_argument("--max-items", type=int, default=2000)
    p.add_argument("--start", help="history window start (prints the cost; add --yes to run)")
    p.add_argument("--end")
    p.add_argument("--no-batch", action="store_true", help="call item by item instead of the Batches API")
    p.add_argument("--poll-seconds", type=float, default=60)
    p.add_argument("--yes", action="store_true")
    p.set_defaults(func=cmd_extract)
    p = ai.add_parser("cycle", help="run one decision now (a test unless --live): threads, synthesis, signals")
    p.add_argument("--kind", choices=("rolling", "daily"), default="rolling")
    p.add_argument("--at", help="decision time of a test decision (default: now)")
    p.add_argument("--live", action="store_true",
                   help="write the live row of the latest scheduled decision time (within 50 minutes of it)")
    p.add_argument("--no-extract", action="store_true")
    p.add_argument("--no-model", action="store_true", help="only the code signal (bottom-up)")
    p.set_defaults(func=cmd_cycle)
    p = ai.add_parser("spend", help="model spending by purpose and model")
    p.add_argument("--days", type=float, default=1)
    p.add_argument("--label", default=LIVE)
    p.set_defaults(func=cmd_spend)
    p = ai.add_parser("state", help="print the global state document")
    p.add_argument("--instrument", default="BTC")
    p.add_argument("--at")
    p.add_argument("--label", default=LIVE)
    p.set_defaults(func=cmd_state)
    p = ai.add_parser("threads", help="print the narrative threads")
    p.add_argument("--at")
    p.add_argument("--label", default=LIVE)
    p.add_argument("--full", action="store_true")
    p.set_defaults(func=cmd_threads)
    p = ai.add_parser("events", help="print recent events (clustered reports)")
    p.add_argument("--instrument", default="BTC")
    p.add_argument("--at")
    p.add_argument("--hours", type=float, default=24)
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--label", default=LIVE)
    p.set_defaults(func=cmd_events)
    p = ai.add_parser("brief", help="print the latest daily briefing (or --date YYYY-MM-DD)")
    p.add_argument("--instrument", default="BTC")
    p.add_argument("--date")
    p.set_defaults(func=cmd_brief)
    p = ai.add_parser("audit", help="print the newest synthesis output (or --input: what it saw)")
    p.add_argument("--instrument", default="BTC")
    p.add_argument("--kind", choices=("rolling", "daily"))
    p.add_argument("--at")
    p.add_argument("--days", type=float, default=2)
    p.add_argument("--input", action="store_true")
    p.add_argument("--label", default=LIVE)
    p.set_defaults(func=cmd_synth_input)
