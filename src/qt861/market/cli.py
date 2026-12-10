"""``qt861 market ...``: archive download, live sync, broker import, calibration, snapshot."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from ..clock import utc_now


def _http(ctx, retries: int = 3):
    from ..collect.http import HttpClient

    return HttpClient(ctx.collect_config().http, retries=retries, max_bytes=200 * 1024 * 1024)


def cmd_download(ctx) -> int:
    from .binance_archive import ArchiveDownloader, archive_settings, configured_datasets

    settings = ctx.settings
    download_url, list_url = archive_settings(settings)
    datasets = configured_datasets(settings, ctx.args.dataset)
    if not datasets:
        raise SystemExit("no matching datasets in settings.yaml market.archive_datasets")
    downloader = ArchiveDownloader(lambda: _http(ctx), ctx.paths.market, download_url=download_url,
                                   list_url=list_url, workers=ctx.args.workers,
                                   cache_dir=ctx.paths.cache / "binance")
    start = _month(ctx.args.start) if ctx.args.start else None
    end = date.fromisoformat(ctx.args.end) if ctx.args.end else None
    failed = 0
    for dataset in datasets:
        report = downloader.sync(dataset, start=start, end=end, verify=ctx.args.verify)
        print(report.describe())
        failed += len(report.failed)
    return 1 if failed else 0


def _month(text: str) -> date:
    return date.fromisoformat(text + "-01") if len(text) == 7 else date.fromisoformat(text)


def cmd_sync(ctx) -> int:
    from .live import LiveSync

    sync = LiveSync(_http(ctx, retries=2), ctx.paths.market, ctx.settings)
    results = sync.sync_instrument(ctx.instrument(ctx.args.instrument),
                                   derivatives=not ctx.args.no_derivatives,
                                   references=not ctx.args.no_references)
    for result in results:
        print(result.describe())
    return 1 if any(r.error for r in results) else 0


def cmd_backfill(ctx) -> int:
    from ..cli import parse_time
    from .live import LiveSync

    instrument = ctx.instrument(ctx.args.instrument)
    sync = LiveSync(_http(ctx, retries=3), ctx.paths.market, ctx.settings)
    start = parse_time(ctx.args.start)
    source = ctx.args.source
    if source == "coinbase":
        ref = next((r for r in instrument.reference_prices if r.get("source") == "coinbase"), None)
        if ref is None:
            raise SystemExit(f"{instrument.code} has no coinbase reference price")
        result = sync.coinbase(ref["symbol"], ctx.args.interval, start=start)
    elif source == "deribit":
        currency = instrument.derivatives.get("deribit_dvol_currency")
        if not currency:
            raise SystemExit(f"{instrument.code} has no deribit_dvol_currency")
        result = sync.deribit_dvol(currency, ctx.args.interval, start=start)
    else:
        raise SystemExit(f"unknown source {source}")
    print(result.describe())
    return 0


def cmd_status(ctx) -> int:
    from .binance_archive import configured_datasets
    from .broker import broker_key
    from .store import SeriesKey, compare_overlap, coverage, load_series

    instrument = ctx.instrument(ctx.args.instrument)
    since = utc_now() - timedelta(days=ctx.args.days) if ctx.args.days else None
    keys = [(d.series, d.time_column, d.interval or ("8h" if d.dataset == "fundingRate" else "5m"))
            for d in configured_datasets(ctx.settings)]
    # Live sync writes 1-minute series; `market backfill` writes hourly ones by default,
    # which are listed only when they exist.
    optional = set()
    for ref in instrument.reference_prices:
        for interval in ("1m", "1h"):
            keys.append((SeriesKey(ref["source"], "spot", "klines", ref["symbol"], interval), "open_time", interval))
        optional.add(keys[-1][0])
    if instrument.derivatives.get("deribit_dvol_currency"):
        for interval in ("1m", "1h"):
            keys.append((SeriesKey("deribit", "index", "dvol", instrument.derivatives["deribit_dvol_currency"],
                                   interval), "open_time", interval))
        optional.add(keys[-1][0])
    if instrument.broker.get("symbol"):
        keys.append((broker_key(instrument.broker["symbol"]), "open_time", "1m"))
    for key, time_col, interval in keys:
        frame = load_series(key, ctx.paths.market, time_col, start=since, columns=None)
        if frame.empty and key in optional:
            continue
        report = coverage(frame, time_col, interval) if not frame.empty else {"rows": 0}
        print(f"{key.describe():<42} {json.dumps(report)}")
        if key.dataset in ("klines", "metrics") and key.source == "binance":
            columns = ["close"] if key.dataset == "klines" else ["sum_open_interest", "sum_taker_long_short_vol_ratio"]
            overlap = compare_overlap(key, ctx.paths.market, time_col, columns)
            if overlap:
                print(f"{'':<42} live vs archive median relative difference: {json.dumps(overlap)}")
    return 0


def cmd_import_broker(ctx) -> int:
    from .broker import ServerClock, import_folder

    folder = Path(ctx.args.folder) if ctx.args.folder else ctx.paths.imports / "broker"
    clock = ServerClock(ctx.args.server_tz or ctx.settings.get("broker.server_tz", "ny_close"))
    report = import_folder(folder, ctx.paths.market, clock, archive=not ctx.args.keep,
                           broker=ctx.settings.get("broker.name", "mt5"))
    print(report.describe())
    return 0


def cmd_calibrate(ctx) -> int:
    from ..cli import parse_time
    from .calibrate import calibrate, model_path

    instrument = ctx.instrument(ctx.args.instrument)
    model = calibrate(
        ctx.paths.market, instrument,
        start=parse_time(ctx.args.start) if ctx.args.start else None,
        end=parse_time(ctx.args.end) if ctx.args.end else None,
        broker=ctx.settings.get("broker.name", "mt5"),
        slippage_bps=float(ctx.settings.get("backtest.slippage_bps", 1.0)),
    )
    spread = model.get("spread_bps") or {}
    basis = model.get("basis_bps") or {}
    print(f"broker history: {model['months_covered']} months ({model['broker_bars']} bars)"
          + ("" if model["enough_history"] else "  -- the plan asks for at least 6 months"))
    print(f"spread (bps): median {spread.get('p50')}, p95 {spread.get('p95')}")
    if basis:
        print(f"basis vs {model['reference']} (bps): median {basis.get('p50')}, "
              f"p05 {basis.get('p05')}, p95 {basis.get('p95')}, half-life {model.get('basis_half_life_minutes')} min")
        print(f"return correlation peaks at lag {model.get('best_lag_minutes')} min"
              + ("" if model.get("time_alignment_ok") else "  -- CHECK broker.server_tz"))
    print(f"cost model: {json.dumps(model['cost_model'])}")
    print(f"saved: {model_path(ctx.paths.market, instrument.code)}")
    return 0 if model.get("time_alignment_ok", True) else 2


def cmd_snapshot(ctx) -> int:
    from ..cli import parse_time
    from ..macro.snapshot import MacroView
    from .snapshot import MarketView

    instrument = ctx.instrument(ctx.args.instrument)
    as_of = parse_time(ctx.args.at) if ctx.args.at else utc_now()
    view = MarketView(ctx.paths.market, instrument, as_of, as_of)
    out = {"market": view.snapshot(as_of), "macro": MacroView(ctx.paths.macro, instrument).snapshot(as_of)}
    print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    return 0


def register(groups) -> None:
    market = groups.add_parser("market", help="market data: archive, live sync, broker data").add_subparsers(
        dest="cmd", required=True)
    p = market.add_parser("download", help="download Binance archive history (resumable)")
    p.add_argument("--dataset", action="append", help="e.g. klines, metrics, or binance/um/klines/BTCUSDT/1m")
    p.add_argument("--start", help="YYYY-MM (default: each dataset's start in settings.yaml)")
    p.add_argument("--end", help="YYYY-MM-DD (default: yesterday)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true", help="re-check stored files against CHECKSUM")
    p.set_defaults(func=cmd_download)
    p = market.add_parser("sync", help="fetch recent bars, funding, open interest, DVOL, USD references")
    p.add_argument("--instrument", default="BTC")
    p.add_argument("--no-derivatives", action="store_true")
    p.add_argument("--no-references", action="store_true")
    p.set_defaults(func=cmd_sync)
    p = market.add_parser("backfill", help="history from Coinbase or Deribit REST")
    p.add_argument("--source", choices=("coinbase", "deribit"), required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--interval", default="1h")
    p.add_argument("--instrument", default="BTC")
    p.set_defaults(func=cmd_backfill)
    p = market.add_parser("status", help="coverage of every stored series")
    p.add_argument("--instrument", default="BTC")
    p.add_argument("--days", type=float, help="only look at the last N days")
    p.set_defaults(func=cmd_status)
    p = market.add_parser("import-broker", help="import MT5 bars, ticks, spec and server time from the drop folder")
    p.add_argument("--folder")
    p.add_argument("--server-tz", help="override broker.server_tz (ny_close, +02:00, Europe/Athens)")
    p.add_argument("--keep", action="store_true", help="leave imported files in place")
    p.set_defaults(func=cmd_import_broker)
    p = market.add_parser("calibrate", help="spread and basis model: broker quotes versus exchange prices")
    p.add_argument("--instrument", default="BTC")
    p.add_argument("--start")
    p.add_argument("--end")
    p.set_defaults(func=cmd_calibrate)
    p = market.add_parser("snapshot", help="print the market and macro snapshot the AI would see")
    p.add_argument("--instrument", default="BTC")
    p.add_argument("--at", help="decision time (default: now)")
    p.set_defaults(func=cmd_snapshot)
