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


# ------------------------------------------------- live run on real data, 2026-12-10


def test_doctor_flags_blocked_and_rate_limited_hosts(tmp_path, monkeypatch, capsys):
    # Binance answered 451 (restricted location) and doctor still printed "reachable".
    import requests

    class Answer:
        def __init__(self, status: int, location: str | None = None) -> None:
            self.status_code = status
            self.headers = {"Location": location} if location else {}

    def get(self, url, **kwargs):
        assert kwargs.get("allow_redirects") is False  # the host's own answer counts
        if "api.binance.com" in url or "fapi.binance.com" in url:
            return Answer(451)
        if "gdeltproject" in url:
            return Answer(429)
        if "cointelegraph" in url:
            return Answer(301, "https://www.cointelegraph.com/rss")
        if "anthropic" in url:
            return Answer(401)
        if "deribit" in url:
            raise requests.ConnectionError("refused")
        return Answer(200)

    monkeypatch.setattr(requests.Session, "get", get)
    assert run(tmp_path, "init") == 0
    assert run(tmp_path, "doctor") == 1
    lines = {line.strip()[:28].strip(): line for line in capsys.readouterr().out.splitlines()
             if line.startswith("  ")}
    assert "451  BLOCKED (HTTP 451" in lines["Binance spot API"]
    assert "429  rate limited" in lines["GDELT"]
    assert "reachable (redirects to www.cointelegraph.com)" in lines["Cointelegraph"]
    assert "401  reachable (asks for a key)" in lines["Anthropic API"]
    assert "FAIL  ConnectionError" in lines["Deribit"]
    assert lines["Kraken"].endswith("200  reachable")
    assert "BlockBeats" not in lines  # its endpoint is gone and the source is off
    assert run(tmp_path, "doctor") == 1
    out = capsys.readouterr().out
    assert "not usable from here: Binance spot API, Binance futures API, Deribit\n" in out
    # Rate limiting passes: listed apart, and on its own it does not fail the check.
    assert "rate limited right now (usually passes; run doctor again later): GDELT" in out
    assert cli.probe_verdict(429) == ("rate limited (try again later)", "limited")
    assert cli.probe_verdict(403) == ("BLOCKED (HTTP 403: restricted location or refused)", "bad")
    assert cli.probe_verdict(503) == ("server error", "bad")
    assert cli.probe_verdict(400) == ("reachable (asks for a key)", "ok")


def test_doctor_tries_the_fred_key_when_it_is_set(tmp_path, monkeypatch, capsys):
    # Doctor probed FRED without the key, so it showed 400 "asks for a key" either way
    # and could not tell whether FRED_API_KEY works.
    import requests

    class Answer:
        headers: dict = {}

        def __init__(self, status: int) -> None:
            self.status_code = status

    sent = {}

    def get(self, url, params=None, **kwargs):
        if "stlouisfed" in url:
            sent["params"] = params
            return Answer(200 if (params or {}).get("api_key") == "GOODKEY123" else 400)
        return Answer(200)

    monkeypatch.setattr(requests.Session, "get", get)
    assert run(tmp_path, "init") == 0
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    assert run(tmp_path, "doctor") == 0
    assert sent["params"] is None
    assert "400  reachable (asks for a key)" in capsys.readouterr().out
    monkeypatch.setenv("FRED_API_KEY", "GOODKEY123")
    assert run(tmp_path, "doctor") == 0
    out = capsys.readouterr().out
    assert sent["params"] == {"api_key": "GOODKEY123"}
    assert "200  reachable (key accepted)" in out and "GOODKEY123" not in out
    monkeypatch.setenv("FRED_API_KEY", "BADKEY456")
    assert run(tmp_path, "doctor") == 1
    out = capsys.readouterr().out
    assert "400  KEY REJECTED (HTTP 400)" in out and "not usable from here: FRED" in out
    assert "BADKEY456" not in out


def test_collect_check_names_only_the_sources_asked_for(tmp_path, monkeypatch, capsys):
    # `collect check --source gdelt_bitcoin` printed every other source as
    # "SKIP (missing API key)".
    from conftest import FakeHttp, response

    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    monkeypatch.setattr(cli.Context, "http", lambda self: FakeHttp(lambda *a: response({})))
    assert run(tmp_path, "init") == 0
    assert run(tmp_path, "collect", "check", "--source", "gdelt_bitcoin") == 0
    out = capsys.readouterr().out
    assert "OK    gdelt_bitcoin" in out and "SKIP" not in out and "cointelegraph" not in out
    assert run(tmp_path, "collect", "check", "--source", "x_btc") == 0
    out = capsys.readouterr().out
    assert out.startswith("SKIP  x_btc") and "(X_BEARER_TOKEN is not set)" in out


def test_collect_status_gate_leaves_out_sources_without_a_key(tmp_path, monkeypatch, capsys):
    # x_btc, never run for want of a token, kept the 7-clean-days gate shut for good.
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    assert run(tmp_path, "init") == 0
    assert run(tmp_path, "collect", "status") == 2
    out = capsys.readouterr().out
    assert "NOT COLLECTED HERE: x_btc (X_BEARER_TOKEN is not set); not part of the gate." in out
    gate = next(line for line in out.splitlines() if line.startswith("GATE NOT PASSED"))
    assert "x_btc" not in gate and "blockbeats_flash" not in out
    monkeypatch.setenv("X_BEARER_TOKEN", "TOKEN")
    assert run(tmp_path, "collect", "status") == 2
    gate = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("GATE NOT PASSED"))
    assert "x_btc" in gate


def test_market_status_lists_backfilled_hourly_series(tmp_path, capsys):
    # `market backfill` writes hourly series by default; `market status` never showed them.
    import pandas as pd

    from qt861.market.store import SeriesKey, write_parquet

    assert run(tmp_path, "init") == 0
    key = SeriesKey("coinbase", "spot", "klines", "BTC-USD", "1h")
    hours = pd.date_range(ts("2026-12-01 00:00"), periods=24, freq="1h").astype("datetime64[ms, UTC]")
    write_parquet(key.live_folder(tmp_path / "data" / "market") / "2026-12-01.parquet",
                  pd.DataFrame({"open_time": hours, "close": 1.0}))
    assert run(tmp_path, "market", "status") == 0
    out = capsys.readouterr().out
    assert "coinbase/spot/klines/BTC-USD/1h" in out and '"rows": 24' in out
    assert "deribit/index/dvol/BTC/1h" not in out  # hourly series are listed once they exist
    assert "deribit/index/dvol/BTC/1m" in out
