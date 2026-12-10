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
