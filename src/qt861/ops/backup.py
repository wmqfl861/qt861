"""Backups of what cannot be downloaded again.

The news archive is the system's evidence: first-seen times cannot be recreated later.
The research and signal databases hold the frozen forward record. Market data can be
downloaded again and is not copied. Databases are copied with SQLite's online backup,
which gives a consistent copy while the scheduler keeps writing.
"""

from __future__ import annotations

import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

from ..clock import utc_now
from ..config import Paths


def _backup_db(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    if temp.exists():
        temp.unlink()
    src = sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True)
    dst = sqlite3.connect(str(temp))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    temp.replace(target)


def _is_dated(path: Path) -> bool:
    try:
        datetime.strptime(path.name, "%Y-%m-%d")
    except ValueError:
        return False
    return path.is_dir()


def backup(paths: Paths, folder: Path, *, keep: int = 7, now: datetime | None = None) -> Path:
    """Copy the databases, macro files and briefings to ``folder/<YYYY-MM-DD>/``.

    Keeps the newest ``keep`` dated copies and removes older ones. Only folders named
    like a date are ever removed. The backup folder must be outside the data folder.
    """
    folder = Path(folder).resolve()
    root = paths.root.resolve()
    if folder == root or root in folder.parents:
        raise ValueError(f"backup folder {folder} is inside the data folder {root}: use another disk")
    stamp = (now or utc_now()).strftime("%Y-%m-%d")
    target = folder / stamp
    databases = [paths.news_db, paths.research_db, paths.signals_db]
    replays = paths.root / "replays"
    if replays.is_dir():
        databases += sorted(replays.glob("*/signals.db"))
    for db in databases:
        if db.is_file():
            _backup_db(db, target / db.relative_to(paths.root))
    for name in ("macro", "briefings", "status"):
        source = paths.root / name
        if source.is_dir():
            shutil.copytree(source, target / name, dirs_exist_ok=True)
    for manifest in sorted(replays.glob("*/manifest.json")) if replays.is_dir() else []:
        destination = target / manifest.relative_to(paths.root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest, destination)
    dated = sorted(p for p in folder.iterdir() if _is_dated(p))
    for old in dated[:-keep] if keep > 0 else []:
        shutil.rmtree(old, ignore_errors=True)
    return target
