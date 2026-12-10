"""``qt861 run``: everything on one machine (news, market data, imports, AI decisions)."""

from __future__ import annotations

import json

from ..clock import utc_now


def cmd_run(ctx) -> int:
    from .lock import AlreadyRunning, lock_path, single_instance
    from .scheduler import Plan, run_all

    args = ctx.args
    plan = Plan(news=not args.no_news, market=not args.no_market, imports=not args.no_imports,
                ai=not args.no_ai, model=not args.no_model)
    try:
        with single_instance(lock_path(ctx.paths.root)):
            return run_all(ctx, plan, status_path=ctx.paths.root / "status" / "run.json", once=args.once)
    except AlreadyRunning as exc:
        raise SystemExit(str(exc)) from None


def cmd_status(ctx) -> int:
    """Print the scheduler's status file: every job's last run and next due time."""
    from ..clock import from_iso

    path = ctx.paths.root / "status" / "run.json"
    if not path.is_file():
        print(f"no status file at {path}: is `qt861 run` running?")
        return 1
    payload = json.loads(path.read_text(encoding="utf-8"))
    age = (utc_now() - from_iso(payload["updated_at"])).total_seconds() / 60
    print(f"pid {payload['pid']}, started {payload['started_at']}, last update {age:.1f} min ago")
    bad = 0
    for name, job in payload["jobs"].items():
        state = "ok" if job.get("last_ok") else ("FAILED" if job.get("last_ok") is False else "-")
        bad += job.get("last_ok") is False
        print(f"{name:<18} {state:<6} runs={job.get('runs', 0):<5} failures={job.get('failures', 0):<4} "
              f"last={str(job.get('last_end') or '-')[:16]} next={str(job.get('next_due') or '-')[:16]} "
              f"{(job.get('last_error') or job.get('last_summary') or '')[:90]}")
    return 1 if bad else 0


def cmd_backup(ctx) -> int:
    from pathlib import Path

    from .backup import backup

    folder = ctx.args.to or ctx.settings.get("backup.folder")
    if not folder:
        raise SystemExit("give --to <folder> or set backup.folder in settings.yaml")
    target = backup(ctx.paths, Path(folder), keep=ctx.args.keep)
    print(f"backup written to {target}")
    return 0


def register(groups) -> None:
    p = groups.add_parser("run", help="run everything on this machine: news, market data, imports, AI decisions")
    p.add_argument("--no-news", action="store_true")
    p.add_argument("--no-market", action="store_true")
    p.add_argument("--no-imports", action="store_true")
    p.add_argument("--no-ai", action="store_true", help="no extraction and no decisions")
    p.add_argument("--no-model", action="store_true", help="decisions with the code signal only (no API key needed)")
    p.add_argument("--once", action="store_true", help="run every job one time, then exit (a setup check)")
    p.set_defaults(func=cmd_run)
    groups.add_parser("status", help="last run of every scheduled job (reads data/status/run.json)") \
        .set_defaults(func=cmd_status)
    p = groups.add_parser("backup", help="copy the news, research and signal databases (consistent online copy)")
    p.add_argument("--to", help="backup folder (default: backup.folder in settings.yaml)")
    p.add_argument("--keep", type=int, default=7, help="dated copies to keep")
    p.set_defaults(func=cmd_backup)
