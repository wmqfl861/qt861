"""``qt861 backtest ...``: replays of history and the evaluation of signal tables."""

from __future__ import annotations

import json
from datetime import date, timedelta

from ..clock import utc_now


def _spec(ctx):
    from ..ai.cli import use_batches
    from ..cli import parse_time
    from .replay import ReplaySpec

    args = ctx.args
    settings = ctx.settings
    start = parse_time(args.start) if args.start else parse_time(str(settings.get("replay.clean_window.start")))
    end = parse_time(args.end) if args.end else utc_now().replace(hour=0, minute=0, second=0, microsecond=0) \
        - timedelta(days=31)
    return ReplaySpec(
        label=args.label, start=start, end=end, kinds=tuple(args.kinds.split(",")), model_set=args.models,
        exclude_sources=tuple(args.exclude_source or ()), x_accounts=args.x_accounts, warmup_days=args.warmup_days,
        batch=use_batches(args.no_batch), budget_usd=args.budget, allow_contaminated=args.allow_contaminated,
    )


def _replay(ctx):
    from .replay import Replay

    return Replay(paths=ctx.paths, settings=ctx.settings, instruments=list(ctx.instruments().values()),
                  spec=_spec(ctx), collect_config=ctx.collect_config(), config_dir=ctx.config_dir)


def cmd_replay(ctx) -> int:
    from .replay import ReplayError

    try:
        replay = _replay(ctx)
        replay.check_window()
        estimate = replay.estimate()
    except ReplayError as exc:
        raise SystemExit(str(exc)) from None
    spec = replay.spec
    print(f"replay {spec.label}: {spec.start:%Y-%m-%d} to {spec.end:%Y-%m-%d}, {', '.join(spec.kinds)}, "
          f"models {json.dumps(estimate['models'])}")
    if estimate["contaminated"]:
        print(f"WARNING: the models' training data runs to {estimate['clean_after']}: part of this replay is "
              "contaminated and only gives an upper bound")
    ext = estimate["extraction"]
    print(f"extraction: {ext['items']} item(s) to read, about {ext['cost_usd']:.2f} USD")
    for kind, row in estimate["decisions"].items():
        print(f"{kind}: {row['decisions']} decision(s) x about {row['per_decision_usd']:.3f} USD = {row['total_usd']:.2f} USD")
    if estimate["rebuilds"]:
        print(f"weekly rebuilds: {estimate['rebuilds']}, about {estimate['rebuild_usd']:.2f} USD")
    print(f"estimated total: about {estimate['total_usd']:.2f} USD"
          + (f" (stops at the budget of {spec.budget_usd:.2f} USD)" if spec.budget_usd else ""))
    if not ctx.args.yes:
        print("dry run: add --yes to start (an interrupted replay continues when started again with the same label)")
        return 0
    outcome = replay.run()
    print(outcome.describe())
    print(f"next: qt861 backtest evaluate --label {spec.label}")
    return 0 if not outcome.failed else 1


def cmd_evaluate(ctx) -> int:
    from ..cli import parse_time
    from ..market.calibrate import cost_model
    from ..store.signals import SignalStore
    from .replay import replay_dir
    from .report import evaluate, live_writing_lags, render_report, write_outputs
    from .returns import PriceHistory

    args = ctx.args
    instrument = ctx.instrument(args.instrument)
    manifest = {}
    if args.live:
        db, folder, title, mode = ctx.paths.signals_db, ctx.paths.reports / "live", "实盘前向记录", "live"
    else:
        if not args.label:
            raise SystemExit("give --label NAME (a replay) or --live")
        folder = replay_dir(ctx.paths, args.label)
        db, title, mode = folder / "signals.db", f"回放 {args.label}", "replay"
        if (folder / "manifest.json").is_file():
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if not db.is_file():
        raise SystemExit(f"no signal table at {db}")
    with SignalStore(db) as store:
        rows = store.rows(instrument=instrument.code, mode=mode)
    if not rows:
        print("no signal rows to evaluate")
        return 1
    start, end = min(r.as_of for r in rows), max(r.as_of for r in rows)
    prices = PriceHistory(ctx.paths.market, instrument, start, end)
    if prices.empty:
        raise SystemExit("no exchange bars for this period: run `qt861 market download` first")
    cost = cost_model(ctx.paths.market, instrument.code, default_bps=float(ctx.settings.get("backtest.default_cost_bps", 5.0)))
    cutoff = date.fromisoformat(manifest["clean_after"]) if manifest.get("clean_after") else None
    holdout = args.holdout_start or ctx.settings.get("backtest.holdout_start")
    lags = {}
    if not args.live and ctx.paths.signals_db.is_file():
        # Replay rows enter as late as live rows really get written.
        with SignalStore(ctx.paths.signals_db) as live_store:
            lags = live_writing_lags(live_store.rows(instrument=instrument.code, mode="live"))
    delay = timedelta(minutes=args.entry_delay_minutes) if args.entry_delay_minutes is not None else None
    result = evaluate(rows, prices, live=args.live, entry_delay=delay, entry_delay_by_kind=lags,
                      holdout_start=parse_time(str(holdout)) if holdout else None,
                      cost=cost, cutoff=cutoff, kinds=args.kind or None)
    report = render_report(result, title=title, manifest=manifest)
    md_path, json_path = write_outputs(folder, result, report)
    words = {"passed": "PASSED", "failed": "not passed", "undetermined": "undetermined (too few held-out decisions)",
             "not_set": "no verdict (no backtest.holdout_start)"}
    for key, res in result["kinds"].items():
        print(f"{key}: {res['decisions']} decisions, gate {words[res['gate']['verdict']]}")
    print(f"report: {md_path}\ndata:   {json_path}")
    return 0


def cmd_list(ctx) -> int:
    from .replay import list_replays

    replays = list_replays(ctx.paths)
    if not replays:
        print("no replays yet")
        return 0
    for record in replays:
        outcome = record.get("outcome") or {}
        print(f"{record['label']:<24} {record['status']:<18} {record['start'][:10]}..{record['end'][:10]} "
              f"{','.join(record.get('kinds') or [])} models={record['models']['daily']} "
              f"done={outcome.get('done', 0)}/{outcome.get('decisions', '?')} cost={outcome.get('cost_usd', 0):.2f} USD"
              + (" CONTAMINATED" if record.get("contaminated") else ""))
    return 0


def register(groups) -> None:
    backtest = groups.add_parser("backtest", help="replays of history and their evaluation").add_subparsers(
        dest="cmd", required=True)
    p = backtest.add_parser("replay", help="run the pipeline over history (prints the cost; --yes to run)")
    p.add_argument("--label", required=True, help="name of the replay, e.g. clean-daily")
    p.add_argument("--start", help="first decision day (default: replay.clean_window.start)")
    p.add_argument("--end", help="last decision day (default: 31 days ago, so returns exist)")
    p.add_argument("--kinds", default="daily", help="daily, rolling or rolling,daily")
    p.add_argument("--models", choices=("clean", "live"), default="clean",
                   help="clean: older models of replay.clean_window; live: the current models")
    p.add_argument("--exclude-source", action="append", help="leave a news source out (ablation), e.g. x_btc")
    p.add_argument("--x-accounts", choices=("all", "added"), default="all",
                   help="all watched X accounts, or only those on the list at the decision date")
    p.add_argument("--warmup-days", type=int, default=14)
    p.add_argument("--no-batch", action="store_true", help="extract item by item (full price)")
    p.add_argument("--budget", type=float, help="stop when this many USD have been spent in this run")
    p.add_argument("--allow-contaminated", action="store_true",
                   help="allow decisions before the models' training cutoff (full-history upper bound)")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(func=cmd_replay)
    p = backtest.add_parser("evaluate", help="rank IC, event study, regimes, increment over price baselines")
    p.add_argument("--label", help="replay to evaluate")
    p.add_argument("--live", action="store_true", help="evaluate the live forward record instead")
    p.add_argument("--instrument", default="BTC")
    p.add_argument("--kind", action="append", choices=("rolling", "daily", "bottom_up", "blend"))
    p.add_argument("--holdout-start", help="start of the held-out period (default: backtest.holdout_start)")
    p.add_argument("--entry-delay-minutes", type=float,
                   help="replays: minutes after the decision to enter (default: the live record's 90th percentile "
                        "writing lag, else 15); live: the least delay after the decision (default 5)")
    p.set_defaults(func=cmd_evaluate)
    backtest.add_parser("list", help="replays and their status").set_defaults(func=cmd_list)
