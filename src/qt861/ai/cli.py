"""``qt861 ai ...``: extraction, one pipeline cycle, and views of what the AI keeps.

Every command reads the live run (run label ``live``) unless ``--label`` names a replay.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta

from ..clock import to_iso, utc_now

LIVE = "live"


def make_client(research, settings, *, run_label: str, live: bool, transport=None, budget_usd=None):
    """The model client. Fallbacks only in live runs (``ai.live_fallbacks``), never in replays."""
    from .llm import AnthropicTransport, LLMClient

    if transport is None:
        transport = AnthropicTransport(max_retries=int(settings.get("ai.max_retries", 4)))
    return LLMClient(research, run_label=run_label, transport=transport,
                     allow_fallbacks=live and bool(settings.get("ai.live_fallbacks", True)),
                     budget_usd=budget_usd)


@contextmanager
def live_pipeline(ctx, *, use_model: bool = True, transport=None) -> Iterator:
    from ..store.research_db import ResearchStore
    from .pipeline import ModelPlan, Pipeline

    settings = ctx.settings
    news = ctx.news_store()
    research = ResearchStore(ctx.paths.research_db)
    signals = ctx.signal_store()
    try:
        llm = make_client(research, settings, run_label=LIVE, live=True, transport=transport) if use_model else None
        yield Pipeline(paths=ctx.paths, settings=settings, instruments=list(ctx.instruments().values()),
                       news=news, research=research, signals=signals, llm=llm, run_label=LIVE, mode="live",
                       models=ModelPlan.live(settings), seed_threads=True)
    finally:
        news.close()
        research.close()
        signals.close()


def _research(ctx):
    from ..store.research_db import ResearchStore

    return ResearchStore(ctx.paths.research_db)


def _at(ctx) -> datetime:
    from ..cli import parse_time

    value = getattr(ctx.args, "at", None)
    return parse_time(value) if value else utc_now()


# ----------------------------------------------------------------- extraction


def estimate_extraction(items, system_chars: int, model: str, *, batch: bool) -> dict:
    """Rough cost of extracting ``items`` (about 3 characters per token, 350 output tokens)."""
    from .extract import MAX_TEXT_CHARS
    from .models import model_info

    if not items:
        return {"items": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    sizes = [len(i.title) + min(len(i.text), MAX_TEXT_CHARS) + 300 for i in items]
    per_item_in = (system_chars + statistics.fmean(sizes)) / 3.0
    input_tokens = int(per_item_in * len(items))
    output_tokens = 350 * len(items)
    info = model_info(model)
    return {"items": len(items), "input_tokens": input_tokens, "output_tokens": output_tokens,
            "cost_usd": round(info.cost(input_tokens, output_tokens, batch=batch), 2)}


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
        estimate = estimate_extraction(todo, len(load_prompt("extract").text), extractor.model,
                                       batch=not args.no_batch)
        print(f"{len(items)} item(s) visible in the window, {len(todo)} to extract with {extractor.model}: "
              f"about {estimate['input_tokens']:,} input and {estimate['output_tokens']:,} output tokens, "
              f"{estimate['cost_usd']:.2f} USD{' (batch, half price)' if not args.no_batch else ''}")
        if not todo:
            return 0
        if not args.yes:
            print("dry run: add --yes to extract")
            return 0
        stats = extractor.run_window(start, end, batch=not args.no_batch, poll_seconds=args.poll_seconds)
        print(stats.describe())
        return 1 if stats.failed else 0


# ---------------------------------------------------------------------- cycle


def cmd_cycle(ctx) -> int:
    args = ctx.args
    as_of = _at(ctx).replace(second=0, microsecond=0)
    with live_pipeline(ctx, use_model=not args.no_model) as pipeline:
        results = pipeline.cycle(args.kind, as_of, extract=not args.no_extract)
    for result in results:
        print(result.describe())
        if result.briefing:
            print(f"  briefing: {result.briefing}")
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
    p = ai.add_parser("cycle", help="run one live decision now: threads, synthesis, signals")
    p.add_argument("--kind", choices=("rolling", "daily"), default="rolling")
    p.add_argument("--at", help="decision time, within the last hour (default: now)")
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
