from __future__ import annotations

import csv

import pytest

from qt861 import cli
from qt861.clock import utc_now
from qt861.store.signals import HorizonSignal, SignalRun, SignalStore

from conftest import ts


def run(tmp_path, *args: str) -> int:
    return cli.main(["--data", str(tmp_path / "data"), *args])


def test_parse_time_forms():
    assert cli.parse_time("2026-12-09") == ts("2026-12-09 00:00")
    assert cli.parse_time("2026-12-09 10:30") == ts("2026-12-09 10:30")
    assert cli.parse_time("2026-12-09T12:30:00+02:00") == ts("2026-12-09 10:30")
    assert cli.parse_time("2026-12-09T10:30:00Z") == ts("2026-12-09 10:30")
    # A negative offset is converted, not relabelled as UTC; "T" without seconds works.
    assert cli.parse_time("2026-12-09T05:30:00-05:00") == ts("2026-12-09 10:30")
    assert cli.parse_time("2026-03-10T09:00") == ts("2026-03-10 09:00")
    assert cli.parse_time("2026-12-09 10:30:15").second == 15
    with pytest.raises(ValueError, match="cannot read"):
        cli.parse_time("next tuesday")


def test_init_doctor_and_empty_status(tmp_path, capsys):
    assert run(tmp_path, "init") == 0
    for name in ("news/news.db", "research/research.db", "signals/signals.db"):
        assert (tmp_path / "data" / name).is_file()
    assert run(tmp_path, "doctor", "--offline") == 0
    out = capsys.readouterr().out
    assert "news sources" in out and "instruments BTC" in out
    # Nothing collected yet: the 7-clean-days gate is not passed.
    assert run(tmp_path, "collect", "status") == 2


def test_signals_export_writes_live_rows_only(tmp_path, capsys):
    run(tmp_path, "init")
    now = utc_now()
    with SignalStore(tmp_path / "data" / "signals" / "signals.db") as store:
        for mode, as_of in (("live", now), ("replay", ts("2025-01-01 00:00"))):
            store.write_run(
                SignalRun(
                    as_of=as_of, instrument="BTC", kind="rolling", mode=mode, model_id="m",
                    prompt_version="p", valid_until=as_of.replace(year=as_of.year + 1),
                    signals=[HorizonSignal("1d", 0.2, 0.5)],
                ),
                now=now,
            )
    assert run(tmp_path, "signals", "export") == 0
    with open(tmp_path / "data" / "signals" / "signal_table.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["mode"] for r in rows] == ["live"]
    assert run(tmp_path, "signals", "show") == 0
    assert "score=+0.20" in capsys.readouterr().out


def test_unknown_instrument_is_a_clear_error(tmp_path):
    with pytest.raises(SystemExit, match="unknown instrument"):
        run(tmp_path, "macro", "cftc", "--instrument", "NOPE")


def test_x_lookup_stops_on_an_http_error(tmp_path, monkeypatch, capsys):
    # Review: an expired token made every account look MISSING.
    from conftest import FakeHttp, response

    run(tmp_path, "init")
    monkeypatch.setenv("X_BEARER_TOKEN", "expired")
    monkeypatch.setattr(cli.Context, "http", lambda self: FakeHttp(
        lambda *a: response({"title": "Unauthorized"}, status=401)))
    with pytest.raises(SystemExit, match="HTTP 401"):
        run(tmp_path, "x", "lookup")
    assert "MISSING" not in capsys.readouterr().out


def test_log_rotation_survives_a_file_another_process_holds(tmp_path, capsys):
    # Review (unverified on Windows): renaming a log another process has open fails there,
    # and every record then printed a logging error. Simulated here with a refusing rename.
    import logging

    from qt861.logsetup import SharedRotatingFileHandler

    handler = SharedRotatingFileHandler(tmp_path / "x.log", maxBytes=300, backupCount=2, encoding="utf-8")
    refused = []

    def refuse(source, dest):
        refused.append(dest)
        raise PermissionError(32, "The process cannot access the file because it is being used by another process")

    handler.rotator = refuse
    logger = logging.getLogger("qt861.test.rotation")
    logger.propagate = False
    logger.addHandler(handler)
    try:
        for i in range(40):
            logger.warning("line %d %s", i, "x" * 40)
        assert len(refused) == 1  # tried once, then left alone for a while
        assert "Logging error" not in capsys.readouterr().err
        assert "line 39" in (tmp_path / "x.log").read_text(encoding="utf-8")
        # Later the file is free again: the next rotation goes through.
        handler.rotator = None
        handler._retry_at = 0.0
        logger.warning("after")
        assert (tmp_path / "x.log.1").is_file()
    finally:
        logger.removeHandler(handler)
        handler.close()
