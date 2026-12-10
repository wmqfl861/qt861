"""Logging to the console and to a rotating file under ``<data>/logs``.

The scheduler (``qt861 run``) writes ``qt861.log``; every other command writes
``qt861-cli.log``, so a command started by hand never holds the scheduler's log open.
Windows cannot rename a file another process has open: when a rotation fails for that
reason, writing goes on in the current file and the rotation is tried again ten minutes
later, instead of printing a logging error for every record.
"""

from __future__ import annotations

import logging
import logging.handlers
import time
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


class SharedRotatingFileHandler(logging.handlers.RotatingFileHandler):
    """A rotating file that tolerates other processes holding it open."""

    retry_seconds = 600.0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._retry_at = 0.0

    def shouldRollover(self, record) -> int:  # noqa: N802 (logging's name)
        if time.monotonic() < self._retry_at:
            return False
        return super().shouldRollover(record)

    def doRollover(self) -> None:  # noqa: N802
        try:
            super().doRollover()
        except OSError:
            self._retry_at = time.monotonic() + self.retry_seconds
            if self.stream is None:
                self.stream = self._open()


def setup_logging(log_dir: Path | None, verbose: bool = False, name: str = "qt861", *,
                  quiet: bool = False) -> None:
    """``quiet`` shows only warnings and errors on the console; the log file keeps everything."""
    root = logging.getLogger()
    if getattr(root, "_qt861_configured", False):
        return
    level = logging.DEBUG if verbose else logging.INFO
    root.setLevel(level)
    console = logging.StreamHandler()
    console.setLevel(logging.WARNING if quiet else level)
    console.setFormatter(logging.Formatter(_FORMAT, "%H:%M:%S"))
    root.addHandler(console)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = SharedRotatingFileHandler(
            log_dir / f"{name}.log", maxBytes=10 * 1024 * 1024, backupCount=10, encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
        file_handler.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(file_handler)
    # Third-party clients are chatty at INFO.
    for noisy in ("urllib3", "httpx", "httpx2", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    root._qt861_configured = True  # type: ignore[attr-defined]
