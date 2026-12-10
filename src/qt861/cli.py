"""Command line: ``python -m qt861 <group> <command>`` (or the ``qt861`` script).

Groups: ``init``, ``doctor``, ``collect``, ``x``, ``macro``, ``market``, ``ai``,
``signals``, ``backtest`` and ``run`` (the all-in-one scheduler for the always-on machine).
Every command accepts ``--data`` and ``--config`` before the group name.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

from .clock import UTC, to_iso, utc_now
from .config import (
    Paths,
    load_collect_config,
    load_dotenv,
    load_instruments,
    load_settings,
    resolve_config_dir,
    resolve_paths,
)
from .logsetup import setup_logging

logger = logging.getLogger("qt861.cli")


class Context:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.paths: Paths = resolve_paths(args.data)
        self.config_dir: Path = resolve_config_dir(args.config)
        for candidate in (self.paths.root / ".env", Path.cwd() / ".env"):
            load_dotenv(candidate)

    @property
    def settings(self):
        return load_settings(self.config_dir)

    def collect_config(self):
        return load_collect_config(self.config_dir / "sources.yaml")

    def instruments(self):
        return load_instruments(self.config_dir)

    def instrument(self, code: str | None = None):
        found = self.instruments()
        code = (code or "BTC").upper()
        if code not in found:
            raise SystemExit(f"unknown instrument {code}; configured: {', '.join(found)}")
        return found[code]

    def http(self):
        from .collect.http import HttpClient

        return HttpClient(self.collect_config().http)

    def news_store(self):
        from .store.news_db import NewsStore

        return NewsStore(self.paths.news_db)

    def signal_store(self):
        from .store.signals import SignalStore

        return SignalStore(self.paths.signals_db)


def parse_time(value: str) -> datetime:
    """``YYYY-MM-DD``, ``YYYY-MM-DD HH:MM[:SS]`` (a ``T`` works too) or full ISO.

    UTC unless an offset is given; a time with an offset (``Z``, ``+08:00``, ``-05:00``)
    is converted to UTC, never relabelled.
    """
    text = value.strip()
    if len(text) == 10:
        return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=UTC)
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text.replace(" ", "T", 1))
    except ValueError:
        raise ValueError(f"cannot read the time {value!r}: use YYYY-MM-DD or YYYY-MM-DD HH:MM (UTC)") from None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


# ------------------------------------------------------------------ init/doctor


def cmd_init(ctx: Context) -> int:
    for path in (
        ctx.paths.news_db.parent, ctx.paths.research_db.parent, ctx.paths.signals_db.parent,
        ctx.paths.market, ctx.paths.macro, ctx.paths.imports / "calendar",
        ctx.paths.imports / "broker", ctx.paths.briefings, ctx.paths.reports, ctx.paths.logs,
    ):
        path.mkdir(parents=True, exist_ok=True)
    ctx.news_store().close()
    ctx.signal_store().close()
    from .store.research_db import ResearchStore

    ResearchStore(ctx.paths.research_db).close()
    print(f"data directory: {ctx.paths.root}")
    print(f"config directory: {ctx.config_dir}")
    print("databases created: news, research, signals")
    return 0


DOCTOR_HOSTS = (
    ("Binance archive", "https://data.binance.vision/?prefix=data/&delimiter=/&max-keys=1"),
    ("Binance archive (S3 path)", "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?prefix=data/&delimiter=/&max-keys=1"),
    ("Binance spot API", "https://api.binance.com/api/v3/ping"),
    ("Binance futures API", "https://fapi.binance.com/fapi/v1/ping"),
    ("Coinbase", "https://api.exchange.coinbase.com/products/BTC-USD"),
    ("Kraken", "https://api.kraken.com/0/public/Time"),
    ("Deribit", "https://www.deribit.com/api/v2/public/test"),
    ("GDELT", "https://api.gdeltproject.org/api/v2/doc/doc?query=bitcoin&mode=ArtList&format=json&maxrecords=1&timespan=1h"),
    ("Federal Reserve", "https://www.federalreserve.gov/feeds/press_all.xml"),
    ("SEC", "https://www.sec.gov/news/pressreleases.rss"),
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("X API", "https://api.x.com/2/openapi.json"),
    # Without a key the API answers 400; its bare host name redirects to another site.
    ("FRED", "https://api.stlouisfed.org/fred/series?series_id=DGS10&file_type=json"),
    ("CFTC", "https://publicreporting.cftc.gov/resource/gpe5-46if.json?$limit=1"),
    ("Anthropic API", "https://api.anthropic.com/v1/models"),
)
#: Hosts probed with their key when it is set: query parameter, environment variable.
DOCTOR_KEYS = {"FRED": ("api_key", "FRED_API_KEY")}


def cmd_doctor(ctx: Context) -> int:
    import os

    import requests

    from .ai.endpoint import Endpoint

    ok = True
    print(f"data directory:   {ctx.paths.root}")
    print(f"config directory: {ctx.config_dir}")
    try:
        sources = ctx.collect_config().sources
        instruments = ctx.instruments()
        print(f"config: {len(sources)} news sources, instruments {', '.join(instruments)}")
    except Exception as exc:  # report every config problem, do not crash
        ok = False
        print(f"config ERROR: {exc}")
    endpoint = Endpoint.from_env()
    ai_key = "ANTHROPIC_API_KEY" if endpoint.is_anthropic and not endpoint.api_key else "QT861_AI_API_KEY"
    for key in (ai_key, "X_BEARER_TOKEN", "FRED_API_KEY"):
        state = "set" if os.environ.get(key) else "missing"
        if key == "ANTHROPIC_API_KEY" and state == "missing":
            state += " (fine if this machine is signed in with `ant auth login`)"
        print(f"{key:<18} {state}")
    ok = doctor_ai(ctx, endpoint) and ok
    if ctx.args.offline:
        return 0 if ok else 1
    print("\nnetwork (HTTP status, or the error):")
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (compatible; feed-collector/0.1)"
    found: dict[str, list[str]] = {"bad": [], "limited": []}
    hosts = [(name, url) for name, url in DOCTOR_HOSTS if name != "Anthropic API" or endpoint.is_anthropic]
    if not endpoint.is_anthropic:
        hosts.append((f"AI ({endpoint.host})", f"{endpoint.base_url}/v1/messages"))
    for name, url in hosts:
        # A host whose key is set is asked with it, to show whether the key works. The
        # key never reaches the output: only the status is printed.
        param, key_var = DOCTOR_KEYS.get(name, (None, None))
        key = os.environ.get(key_var) if key_var else None
        try:
            # Not following redirects: the answer of this host is what counts.
            response = session.get(url, params={param: key} if key else None, timeout=10,
                                   stream=True, allow_redirects=False)
            verdict, state = probe_verdict(response.status_code, response.headers.get("Location"),
                                           with_key=bool(key))
            print(f"  {name:<28} {response.status_code:>4}  {verdict}")
        except requests.RequestException as exc:
            state = "bad"
            print(f"  {name:<28} FAIL  {type(exc).__name__}")
        found.setdefault(state, []).append(name)
    if found["bad"]:
        print(f"\nnot usable from here: {', '.join(found['bad'])}")
    if found["limited"]:
        print(f"rate limited right now (usually passes; run doctor again later): {', '.join(found['limited'])}")
    return 0 if ok and not found["bad"] else 1


def doctor_ai(ctx: Context, endpoint) -> bool:
    """Where the model calls go and with which models; False when that cannot work."""
    from .ai.pipeline import ModelPlan

    print(f"AI: {endpoint.describe()}")
    try:
        plan = ModelPlan.live(ctx.settings, endpoint)
    except Exception as exc:  # report every config problem, do not crash
        print(f"AI config ERROR: {exc}")
        return False
    roles = (("extract", plan.extract_model, plan.extract_effort), ("rolling", plan.rolling_model, plan.rolling_effort),
             ("daily", plan.daily_model, plan.daily_effort), ("threads", plan.threads_model, plan.threads_effort))
    print("AI models: " + ", ".join(f"{role} {model} (effort {effort or '-'})" for role, model, effort in roles))
    refusal = endpoint.refusal(plan.models())
    if refusal:
        print(f"AI config ERROR: {refusal}")
    return not refusal


def probe_verdict(status: int, location: str | None = None, *, with_key: bool = False) -> tuple[str, str]:
    """What a doctor probe's HTTP status means, and the host's state: ``ok``,
    ``limited`` (rate limited: passes) or ``bad`` (blocked, failing). ``with_key``: the
    probe sent the host's API key."""
    from urllib.parse import urlsplit

    if with_key and status == 200:
        return "reachable (key accepted)", "ok"
    if with_key and status in (400, 401):
        return f"KEY REJECTED (HTTP {status})", "bad"
    if status in (451, 403):
        # Binance answers 451 to restricted regions; 403 is a regional, firewall or bot block.
        return f"BLOCKED (HTTP {status}: restricted location or refused)", "bad"
    if status == 429:
        return "rate limited (try again later)", "limited"
    if status >= 500:
        return "server error", "bad"
    if 300 <= status < 400:
        target = urlsplit(location or "").hostname
        return (f"reachable (redirects to {target})" if target else "reachable (redirects)"), "ok"
    if status in (400, 401):
        return "reachable (asks for a key)", "ok"
    return "reachable", "ok"


# --------------------------------------------------------------------- collect


def cmd_collect_check(ctx: Context) -> int:
    """Fetch every source once without storing anything; print what came back."""
    from .collect.base import FetchError
    from .collect.runner import build_collectors, missing_key
    from .store.news_db import SourceState

    config = ctx.collect_config()
    collectors = build_collectors(config, ctx.http(), only=ctx.args.source or None)
    failures = 0
    for collector in collectors:
        source = collector.source
        try:
            result = collector.fetch(SourceState())
            newest = max((i.published_at for i in result.items if i.published_at), default=None)
            print(f"OK    {source.id:<20} {len(result.items):>4} items, newest {newest or '-'}")
            for item in result.items[:2]:
                print(f"        - {item.title[:90]}")
        except FetchError as exc:
            failures += 1
            print(f"FAIL  {source.id:<20} {exc}")
    # Only the sources asked for (all enabled ones by default) that could not run here.
    wanted = set(ctx.args.source) if ctx.args.source else {s.id for s in config.enabled_sources()}
    for source in config.sources:
        if source.id in wanted and (missing := missing_key(source)):
            print(f"SKIP  {source.id:<20} ({missing} is not set)")
    return 1 if failures else 0


def cmd_collect_once(ctx: Context) -> int:
    from .collect.runner import Runner, build_collectors

    config = ctx.collect_config()
    with ctx.news_store() as store:
        runner = Runner(store, build_collectors(config, ctx.http(), only=ctx.args.source or None))
        outcomes = runner.run_once(force=True)
    bad = [o for o in outcomes if not o.ok]
    for outcome in outcomes:
        state = "ok" if outcome.ok else f"FAILED: {outcome.error}"
        print(f"{outcome.source_id:<20} new={outcome.stats.n_new:<4} changed={outcome.stats.n_changed:<3} {state}")
    return 1 if bad else 0


def cmd_collect_run(ctx: Context) -> int:
    from .collect.runner import Runner, build_collectors

    config = ctx.collect_config()
    with ctx.news_store() as store:
        Runner(store, build_collectors(config, ctx.http())).run_forever()
    return 0


def cmd_collect_status(ctx: Context) -> int:
    from .collect.runner import missing_key
    from .collect.status import build_status, format_status, gate_passed

    config = ctx.collect_config()
    now = utc_now()
    # A source this machine has no key for is not collected here, so it cannot hold the
    # gate back; it is listed below the table instead.
    active = [s for s in config.enabled_sources() if not missing_key(s)]
    inactive = {s.id: missing_key(s) for s in config.enabled_sources() if missing_key(s)}
    with ctx.news_store() as store:
        statuses = build_status(store, active, now, window=timedelta(days=ctx.args.days))
    print(format_status(statuses, now, inactive=inactive))
    return 0 if gate_passed(statuses) else 2


def cmd_collect_backfill_gdelt(ctx: Context) -> int:
    from .collect.gdelt import backfill_gdelt
    from .store.news_db import SourceRecord

    config = ctx.collect_config()
    source = config.source(ctx.args.source)
    start, end = parse_time(ctx.args.start), parse_time(ctx.args.end)
    with ctx.news_store() as store:
        store.register_source(
            SourceRecord(source.id, source.kind, source.name, source.category, source.url, source.lang),
            utc_now(),
        )
        made, new = backfill_gdelt(store, ctx.http(), source, start, end)
    print(f"{made} requests, {new} new items")
    return 0


# --------------------------------------------------------------------------- X


def _x_parts(ctx: Context):
    import os

    from .collect.x_api import XClient
    from .config import load_watchlist

    config = ctx.collect_config()
    source = config.source(ctx.args.source)
    accounts = load_watchlist(config.base_dir / source.options["watchlist"])
    token = os.environ.get(str(source.options.get("token_env", "X_BEARER_TOKEN")), "")
    return config, source, accounts, token, XClient


def cmd_x_lookup(ctx: Context) -> int:
    """Check that every watch-list account exists (billed per user, about 0.010 USD); keeps
    their ids so that a later check can tell a renamed account from a deleted one."""
    from .collect.base import FetchError
    from .collect.x_api import check_accounts, load_account_ids, save_account_ids

    config, source, accounts, token, _ = _x_parts(ctx)
    if not token:
        raise SystemExit("X_BEARER_TOKEN is not set")
    news_dir = ctx.paths.news_db.parent
    try:
        check = check_accounts(ctx.http(), token, [a.username for a in accounts], load_account_ids(news_dir))
    except FetchError as exc:
        raise SystemExit(f"{exc}\nNothing was checked: look at X_BEARER_TOKEN and the account's credits.") from None
    save_account_ids(news_dir, check, utc_now())
    for account in accounts:
        name = account.username
        if name.lower() in check.found:
            print(f"OK      @{name:<18} id={check.found[name.lower()]}")
        elif name in check.renamed:
            print(f"RENAMED @{name:<18} now @{check.renamed[name]}: change it in the watch list")
        else:
            print(f"MISSING @{name}")
    return 1 if check.missing else 0


def cmd_x_backfill(ctx: Context) -> int:
    from .collect.x_api import backfill_x, estimate_backfill_cost
    from .store.news_db import SourceRecord

    config, source, accounts, token, XClient = _x_parts(ctx)
    if ctx.args.core:
        accounts = tuple(a for a in accounts if a.core)
    start, end = parse_time(ctx.args.start), parse_time(ctx.args.end)
    estimate = estimate_backfill_cost(len(accounts), start, end, ctx.args.posts_per_year)
    print("Estimated:", estimate.describe())
    if not ctx.args.yes:
        print("Nothing fetched. Re-run with --yes to spend it (set --max-posts as a cap).")
        return 0
    if not token:
        raise SystemExit("X_BEARER_TOKEN is not set")
    client = XClient(ctx.http(), token)
    with ctx.news_store() as store:
        store.register_source(SourceRecord(source.id, source.kind, source.name, source.category), utc_now())
        stats = backfill_x(store, client, source.id, accounts, start, end, max_posts=ctx.args.max_posts)
    print(f"read {client.posts_read} posts, stored {stats.n_new} new items")
    return 0


# ----------------------------------------------------------------------- macro


def cmd_macro_fred(ctx: Context) -> int:
    import os

    from .collect.base import FetchError
    from .macro.fred import update_series

    if not os.environ.get("FRED_API_KEY"):
        print("FRED_API_KEY is not set (free key: https://fred.stlouisfed.org/docs/api/api_key.html)")
        return 1
    instrument = ctx.instrument(ctx.args.instrument)
    series_ids = ctx.args.series or list(instrument.fred_series)
    http = ctx.http()
    failed = []
    for series_id in series_ids:
        try:
            print(update_series(http, ctx.paths.macro, series_id, full=ctx.args.full).describe())
        except FetchError as exc:  # one series down must not stop the others
            failed.append(series_id)
            print(f"{series_id:<10} FAILED: {exc}")
        except Exception as exc:
            logger.exception("macro fred %s failed", series_id)
            failed.append(series_id)
            print(f"{series_id:<10} FAILED: {type(exc).__name__}: {exc}")
    if failed:
        print(f"\n{len(failed)} of {len(series_ids)} series failed: {', '.join(failed)}")
        return 1
    return 0


def cmd_macro_cftc(ctx: Context) -> int:
    from .macro.cftc import DEFAULT_DATASET, fetch_reports, save_reports

    instrument = ctx.instrument(ctx.args.instrument)
    name_like = instrument.cftc.get("name_like") or instrument.code
    dataset = ctx.settings.get("macro.cftc_dataset", DEFAULT_DATASET)
    frame = fetch_reports(ctx.http(), name_like, dataset=dataset)
    path = save_reports(ctx.paths.macro, instrument.code, frame, seen_at=utc_now())
    print(f"{len(frame)} rows -> {path}")
    return 0


def cmd_macro_calendar(ctx: Context) -> int:
    from .macro.calendar import import_folder
    from .market.broker import ServerClock

    folder = Path(ctx.args.folder) if ctx.args.folder else ctx.paths.imports / "calendar"
    if not any(folder.glob("*.csv")):
        print(f"no CSV files in {folder}")
        return 0
    clock = ServerClock(ctx.settings.get("broker.server_tz", "ny_close"))
    report = import_folder(folder, ctx.paths.macro, clock, market_dir=ctx.paths.market,
                           broker_folder=ctx.paths.imports / "broker", broker=ctx.settings.get("broker.name", "mt5"),
                           live=not ctx.args.history, archive=ctx.args.archive)
    print(report.describe())
    return 1 if report.failed else 0


# --------------------------------------------------------------------- signals


def cmd_signals_export(ctx: Context) -> int:
    target = Path(ctx.args.out) if ctx.args.out else ctx.paths.signals_csv
    with ctx.signal_store() as store:
        count = store.export_csv(target, mode=ctx.args.mode, instrument=ctx.args.instrument)
    print(f"{count} rows -> {target}")
    return 0


def cmd_signals_show(ctx: Context) -> int:
    from .store.signals import SignalStore

    path = ctx.paths.check / "signals.db" if ctx.args.check else ctx.paths.signals_db
    if ctx.args.check and not path.is_file():
        print("no test decisions yet (qt861 ai cycle or qt861 run --once write them)")
        return 0
    with SignalStore(path) as store:
        rows = store.rows(instrument=ctx.args.instrument, mode=ctx.args.mode)
    for row in rows[-ctx.args.last :]:
        print(
            f"{to_iso(row.as_of)} {row.instrument} {row.kind:<9} {row.horizon} "
            f"score={row.score:+.2f} conviction={row.conviction:.2f} regime={row.regime or '-'} "
            f"{row.model_id}"
        )
    return 0


# ---------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qt861", description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="data directory (default: $QT861_DATA_DIR or ./data)")
    parser.add_argument("--config", help="config directory (default: <repo>/config)")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="console shows only warnings and errors (the log file keeps everything)")
    groups = parser.add_subparsers(dest="group", required=True)

    groups.add_parser("init", help="create the data folders and databases").set_defaults(func=cmd_init)
    doctor = groups.add_parser("doctor", help="check config, API keys and which hosts are reachable")
    doctor.add_argument("--offline", action="store_true", help="skip the network checks")
    doctor.set_defaults(func=cmd_doctor)

    collect = groups.add_parser("collect", help="news collection").add_subparsers(dest="cmd", required=True)
    p = collect.add_parser("check", help="fetch each source once, store nothing, print the result")
    p.add_argument("--source", action="append")
    p.set_defaults(func=cmd_collect_check)
    p = collect.add_parser("once", help="fetch every source once and store")
    p.add_argument("--source", action="append")
    p.set_defaults(func=cmd_collect_once)
    collect.add_parser("run", help="collect forever on each source's interval").set_defaults(func=cmd_collect_run)
    p = collect.add_parser("status", help="health per source and the 7-clean-days gate")
    p.add_argument("--days", type=float, default=7)
    p.set_defaults(func=cmd_collect_status)
    p = collect.add_parser("backfill-gdelt", help="fetch GDELT history into the archive")
    p.add_argument("--source", default="gdelt_bitcoin")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.set_defaults(func=cmd_collect_backfill_gdelt)

    x = groups.add_parser("x", help="X (Twitter) watch list").add_subparsers(dest="cmd", required=True)
    p = x.add_parser("lookup", help="check that every watch-list account exists")
    p.add_argument("--source", default="x_btc")
    p.set_defaults(func=cmd_x_lookup)
    p = x.add_parser("backfill", help="full-archive history (prints the cost first)")
    p.add_argument("--source", default="x_btc")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--core", action="store_true", help="only accounts marked core")
    p.add_argument("--posts-per-year", type=float, default=3000)
    p.add_argument("--max-posts", type=int, help="stop after reading this many posts")
    p.add_argument("--yes", action="store_true", help="really fetch (and pay)")
    p.set_defaults(func=cmd_x_backfill)

    macro = groups.add_parser("macro", help="FRED, CFTC and the MT5 calendar").add_subparsers(dest="cmd", required=True)
    p = macro.add_parser("fred", help="download all vintages of the instrument's FRED series")
    p.add_argument("--instrument", default="BTC")
    p.add_argument("--series", nargs="*")
    p.add_argument("--full", action="store_true",
                   help="download every vintage again (default: only from the newest stored vintage on)")
    p.set_defaults(func=cmd_macro_fred)
    p = macro.add_parser("cftc", help="download CFTC positioning reports")
    p.add_argument("--instrument", default="BTC")
    p.set_defaults(func=cmd_macro_cftc)
    p = macro.add_parser("calendar", help="merge calendar CSVs exported by the MT5 agent")
    p.add_argument("--folder")
    p.add_argument("--history", action="store_true", help="files hold history exported after the fact")
    p.add_argument("--archive", action="store_true", help="move imported files to imported/")
    p.set_defaults(func=cmd_macro_calendar)

    signals = groups.add_parser("signals", help="the signal table").add_subparsers(dest="cmd", required=True)
    p = signals.add_parser("export", help="write the signal table CSV for the MT5 side")
    p.add_argument("--out")
    p.add_argument("--mode", default="live")
    p.add_argument("--instrument")
    p.set_defaults(func=cmd_signals_export)
    p = signals.add_parser("show", help="print recent signal rows")
    p.add_argument("--instrument")
    p.add_argument("--mode")
    p.add_argument("--last", type=int, default=20)
    p.add_argument("--check", action="store_true",
                   help="the test decisions of `ai cycle` and `run --once` (data/check), not the live table")
    p.set_defaults(func=cmd_signals_show)

    for register in _EXTRA_GROUPS:
        register(groups)
    return parser


#: Later modules (market, ai, backtest, run) add their groups here.
_EXTRA_GROUPS: list = []


def main(argv: list[str] | None = None) -> int:
    from . import cli_ext  # noqa: F401  registers the market/ai/backtest/run groups

    parser = build_parser()
    args = parser.parse_args(argv)
    ctx = Context(args)
    setup_logging(ctx.paths.logs if args.group not in ("doctor",) else None, args.verbose, quiet=args.quiet,
                  name="qt861" if args.group == "run" else "qt861-cli")
    return int(args.func(ctx) or 0)


if __name__ == "__main__":
    sys.exit(main())
