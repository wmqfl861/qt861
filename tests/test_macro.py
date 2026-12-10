from __future__ import annotations

import json
import math
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from qt861.macro import calendar as cal
from qt861.macro.cftc import (
    DELAYED_RELEASES,
    RELEASE_SAFETY,
    load_reports,
    parse_rows,
    release_time,
    reports_as_of,
    reports_path,
    save_reports,
)
from qt861.macro.fred import (
    FredSeries,
    fetch_vintages,
    load_series,
    parse_observations,
    save_series,
)

from conftest import FakeHttp, response, ts


def test_fred_vintages_are_read_as_of(tmp_path):
    payload = {"count": 3, "observations": [
        # CPI for November first published 2026-12-10 as 300.0, revised on 2027-01-15.
        {"realtime_start": "2026-12-10", "realtime_end": "2027-01-14", "date": "2026-11-01", "value": "300.0"},
        {"realtime_start": "2027-01-15", "realtime_end": "9999-12-31", "date": "2026-11-01", "value": "300.4"},
        {"realtime_start": "2026-11-12", "realtime_end": "9999-12-31", "date": "2026-10-01", "value": "299.0"},
    ]}
    series = fetch_vintages(FakeHttp(lambda *a: response(payload)), "CPIAUCSL", api_key="k")
    # CPI has a fixed 08:30 New York release time: visible 13:35 UTC on release day.
    assert series.latest_as_of(ts("2026-12-10 13:00")) == (date(2026, 10, 1), 299.0)
    assert series.latest_as_of(ts("2026-12-10 13:40")) == (date(2026, 11, 1), 300.0)
    assert series.latest_as_of(ts("2027-01-20 00:00")) == (date(2026, 11, 1), 300.4)
    path = save_series(tmp_path, series)
    again = load_series(tmp_path, "CPIAUCSL")
    assert path.exists() and again.latest_as_of(ts("2027-01-20 00:00")) == (date(2026, 11, 1), 300.4)


def test_fred_revision_day_keeps_the_old_vintage_until_release():
    # Review L9: payrolls revise the two previous months. On release day the old vintage
    # ends the day before, and the new one is visible only from 08:35 New York.
    frame = parse_observations({"observations": [
        {"realtime_start": "2026-10-02", "realtime_end": "9999-12-31", "date": "2026-09-01", "value": "158900"},
        {"realtime_start": "2026-11-06", "realtime_end": "2026-12-03", "date": "2026-10-01", "value": "159000"},
        {"realtime_start": "2026-12-04", "realtime_end": "9999-12-31", "date": "2026-10-01", "value": "159050"},
        {"realtime_start": "2026-12-04", "realtime_end": "9999-12-31", "date": "2026-11-01", "value": "159200"},
    ]})
    series = FredSeries("PAYEMS", frame)
    # The daily decision at 00:10 UTC on release day still sees October as first published.
    assert series.latest_as_of(ts("2026-12-04 00:10")) == (date(2026, 10, 1), 159000.0)
    assert series.latest_as_of(ts("2026-12-04 13:30")) == (date(2026, 10, 1), 159000.0)
    after = series.history_as_of(ts("2026-12-04 13:40"))
    assert series.latest_as_of(ts("2026-12-04 13:40")) == (date(2026, 11, 1), 159200.0)
    assert after[pd.Timestamp("2026-10-01")] == 159050.0


def test_fred_default_visibility_is_next_day():
    frame = parse_observations({"observations": [
        {"realtime_start": "2026-12-09", "realtime_end": "9999-12-31", "date": "2026-12-08", "value": "3.88"},
        {"realtime_start": "2026-12-09", "realtime_end": "9999-12-31", "date": "2026-12-07", "value": "."},
    ]})
    series = FredSeries("DFF", frame)
    assert series.latest_as_of(ts("2026-12-09 23:59")) is None
    assert series.latest_as_of(ts("2026-12-10 00:00")) == (date(2026, 12, 8), 3.88)
    assert math.isnan(series.history_as_of(ts("2026-12-10 00:00")).iloc[0])


def test_cftc_release_alignment():
    frame = parse_rows([
        {"report_date_as_yyyy_mm_dd": "2026-12-01T00:00:00.000", "market_and_exchange_names": "BITCOIN - CHICAGO MERCANTILE EXCHANGE",
         "open_interest_all": "30000", "lev_money_positions_long": "5000"},
        {"report_date_as_yyyy_mm_dd": "2026-12-01T00:00:00.000", "market_and_exchange_names": "MICRO BITCOIN - CHICAGO MERCANTILE EXCHANGE",
         "open_interest_all": "9000"},
    ])
    assert frame["open_interest_all"].dtype.kind in "if"
    assert release_time(date(2026, 12, 1), safe=False) == ts("2026-12-04 20:30")
    # with the holiday margin the report is only used from Monday evening
    assert reports_as_of(frame, ts("2026-12-05 00:00")).empty
    out = reports_as_of(frame, ts("2026-12-08 00:00"), market="BITCOIN - CHICAGO MERCANTILE EXCHANGE")
    assert len(out) == 1 and out.iloc[0]["lev_money_positions_long"] == 5000


def _cftc_rows(*report_dates: str, market: str = "BITCOIN - CHICAGO MERCANTILE EXCHANGE") -> list[dict]:
    return [{"report_date_as_yyyy_mm_dd": f"{d}T00:00:00.000", "market_and_exchange_names": market,
             "open_interest_all": str(30000 + i), "lev_money_positions_long": str(5000 + i)}
            for i, d in enumerate(report_dates)]


def test_cftc_shutdown_backlog_is_not_seen_early():
    # Review B1: after the 2025 lapse in appropriations the 2025-10-14 report came out on
    # 2025-11-25; the Friday rule had it visible from 2025-10-20.
    assert release_time(date(2025, 10, 14)) == ts("2025-11-26 05:00")  # 00:00 New York the day after
    assert release_time(date(2025, 12, 23)) == ts("2026-01-01 05:00")
    new_york = ZoneInfo("America/New_York")
    for report_date, published in DELAYED_RELEASES.items():
        friday = report_date + timedelta(days=(4 - report_date.weekday()) % 7 or 7)
        rule = datetime.combine(friday, time(15, 30), new_york) + RELEASE_SAFETY
        # Each listed release is later than the rule with its margin, and counts from the day after.
        assert release_time(report_date) > rule
        assert release_time(report_date).astimezone(new_york) == datetime.combine(
            published + timedelta(days=1), time(0, 0), new_york)
    frame = parse_rows(_cftc_rows("2025-09-23", "2025-09-30", "2025-10-07", "2025-10-14"))
    seen = reports_as_of(frame, ts("2025-11-20 12:00"))
    assert [str(d) for d in seen["report_date"]] == ["2025-09-23", "2025-09-30"]
    assert len(reports_as_of(frame, ts("2025-11-26 06:00"))) == 4
    # Regular weeks keep the Friday rule and its margin.
    assert release_time(date(2026, 12, 1)) == ts("2026-12-04 20:30") + RELEASE_SAFETY


def test_cftc_reports_count_from_their_first_download(tmp_path):
    macro = tmp_path / "macro"
    # First download: history, timed by the rule.
    save_reports(macro, "BTC", parse_rows(_cftc_rows("2026-11-17", "2026-11-24")), seen_at=ts("2026-12-01 00:00"))
    stored = load_reports(macro, "BTC")
    assert stored["first_seen_at"].isna().all()
    assert list(stored["release_at"]) == [release_time(date(2026, 11, 17)), release_time(date(2026, 11, 24))]
    # A later download brings a new report (Wednesday data, published two days later) and
    # a renamed market for an old date.
    rows = _cftc_rows("2026-11-17", "2026-11-24", "2026-12-02")
    rows += _cftc_rows("2026-11-24", market="BITCOIN - CME (RENAMED)")
    save_reports(macro, "BTC", parse_rows(rows), seen_at=ts("2026-12-04 21:00"))
    stored = load_reports(macro, "BTC").set_index(["report_date", "market_and_exchange_names"])
    new = stored.loc[(date(2026, 12, 2), "BITCOIN - CHICAGO MERCANTILE EXCHANGE")]
    assert new["first_seen_at"] == ts("2026-12-04 21:00") and new["release_at"] == ts("2026-12-04 21:00")
    renamed = stored.loc[(date(2026, 11, 24), "BITCOIN - CME (RENAMED)")]
    assert pd.isna(renamed["first_seen_at"]) and renamed["release_at"] == release_time(date(2026, 11, 24))
    # The sighting survives later downloads, and a row the source dropped is kept.
    save_reports(macro, "BTC", parse_rows(_cftc_rows("2026-11-24", "2026-12-02")), seen_at=ts("2026-12-08 00:00"))
    again = load_reports(macro, "BTC")
    assert len(again) == 4
    kept = again[again["report_date"] == date(2026, 12, 2)].iloc[0]
    assert kept["first_seen_at"] == ts("2026-12-04 21:00")
    assert reports_as_of(again, ts("2026-12-04 20:59"))["report_date"].max() == date(2026, 11, 24)
    assert reports_as_of(again, ts("2026-12-04 21:00"))["report_date"].max() == date(2026, 12, 2)


def test_cftc_file_from_older_rules_is_retimed(tmp_path):
    # A file written before the late-release table must not keep the early times.
    macro = tmp_path / "macro"
    frame = parse_rows(_cftc_rows("2025-10-14"))
    frame["release_at"] = ts("2025-10-20 20:30")
    path = reports_path(macro, "BTC")
    path.parent.mkdir(parents=True)
    frame.to_parquet(path, index=False)
    assert load_reports(macro, "BTC").iloc[0]["release_at"] == ts("2025-11-26 05:00")


def test_snapshot_keeps_numpy_integer_positions(tmp_path):
    # Review: CFTC position counts are numpy integers and were filtered out.
    from qt861.config import REPO_ROOT, load_instruments
    from qt861.macro.snapshot import MacroView

    btc = load_instruments(REPO_ROOT / "config")["BTC"]
    market = btc.cftc.get("primary_market")
    macro = tmp_path / "macro"
    save_reports(macro, "BTC", parse_rows(_cftc_rows("2026-11-24", market=market)), seen_at=ts("2026-12-01 00:00"))
    view = MacroView(macro, btc)
    latest = view.snapshot(ts("2026-12-09 00:00"))["cftc_latest"]
    assert latest["open_interest_all"] == 30000 and type(latest["open_interest_all"]) is int
    json.dumps(latest)


def _write_export(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def test_calendar_merge_and_time_discipline(tmp_path):
    export = tmp_path / "cal1.csv"
    _write_export(export, [
        {"value_id": "1", "event_id": "10", "event_name": "Nonfarm Payrolls", "country_code": "US", "currency": "USD",
         "importance": "high", "time_utc": "2026-12-11T13:30:00Z", "actual": "", "forecast": "150", "previous": "120"},
        {"value_id": "2", "event_id": "11", "event_name": "CPI m/m", "country_code": "US", "currency": "USD",
         "importance": "3", "time_utc": "2026-12-08 13:30:00", "actual": "0.4", "forecast": "0.3", "previous": "0.2"},
        {"value_id": "3", "event_id": "12", "event_name": "Minor", "country_code": "US", "currency": "USD",
         "importance": "low", "time_utc": "2026-12-11T15:00:00Z"},
    ])
    assert cal.merge_exports(tmp_path, [export], imported_at=ts("2026-12-09 10:00")) == 3
    frame = cal.load_calendar(tmp_path)
    upcoming = cal.upcoming_events(frame, ts("2026-12-09 12:00"), currencies=("USD",))
    assert list(upcoming["event_name"]) == ["Nonfarm Payrolls"]
    # schedule first seen at import time: unknown before it
    assert cal.upcoming_events(frame, ts("2026-12-09 09:00")).empty
    recent = cal.recent_releases(frame, ts("2026-12-09 12:00"), hours=48)
    assert list(recent["event_name"]) == ["CPI m/m"] and abs(recent.iloc[0]["surprise"] - 0.1) < 1e-9
    assert cal.recent_releases(frame, ts("2026-12-08 13:32"), hours=48).empty  # within release delay

    # re-import with the actual filled in: one row changes, first import time kept
    export2 = tmp_path / "cal2.csv"
    _write_export(export2, [
        {"value_id": "1", "event_id": "10", "event_name": "Nonfarm Payrolls", "country_code": "US", "currency": "USD",
         "importance": "high", "time_utc": "2026-12-11T13:30:00Z", "actual": "180", "forecast": "150", "previous": "120"},
    ])
    assert cal.merge_exports(tmp_path, [export2], imported_at=ts("2026-12-11 13:40")) == 1
    frame = cal.load_calendar(tmp_path)
    row = frame[frame["value_id"] == "1"].iloc[0]
    assert row["first_imported_at"] == "2026-12-09T10:00:00.000Z" and row["actual"] == 180
    # a replay before the release never sees the actual value
    assert cal.upcoming_events(frame, ts("2026-12-10 00:00"))["actual"].isna().all()


def test_calendar_history_import_uses_schedule_lead(tmp_path):
    export = tmp_path / "hist.csv"
    _write_export(export, [{"value_id": "9", "event_name": "FOMC", "currency": "USD", "importance": "3",
                            "time_utc": "2025-06-18T18:00:00Z"}])
    cal.merge_exports(tmp_path, [export], imported_at=ts("2026-12-09 10:00"), live=False)
    frame = cal.load_calendar(tmp_path)
    assert len(cal.upcoming_events(frame, ts("2025-06-15 00:00"), hours=24 * 5)) == 1  # within the 7-day lead
    assert cal.upcoming_events(frame, ts("2025-06-10 00:00"), hours=24 * 9).empty


def test_calendar_accepts_server_time_with_a_clock(tmp_path):
    from qt861.macro.calendar import load_calendar, merge_exports
    from qt861.market.broker import ServerClock

    path = tmp_path / "cal.csv"
    path.write_text("value_id,event_name,currency,importance,time_server,forecast\n"
                    "7,Nonfarm Payrolls,USD,high,2026.01.09 15:30,50\n")
    merge_exports(tmp_path, [path], imported_at=ts("2026-01-05 00:00"), clock=ServerClock("ny_close"))
    calendar = load_calendar(tmp_path)
    assert calendar["time_utc"].tolist() == ["2026-01-09T13:30:00.000Z"]
    assert calendar["importance"].tolist() == [3.0]


def test_calendar_import_checks_the_server_clock_file_by_file(tmp_path):
    """L10: server times are checked like broker bars; one bad file never blocks the rest."""
    from qt861.macro.calendar import import_folder, load_calendar
    from qt861.market.broker import ServerClock

    drop, broker_drop, market = tmp_path / "cal", tmp_path / "broker", tmp_path / "market"
    drop.mkdir()
    broker_drop.mkdir()
    # The broker really follows the European switch: on 2026-03-16 (US already on summer
    # time, Europe not yet) its server runs at UTC+2, while ny_close says UTC+3.
    measured = ts("2026-03-16 12:00")
    (broker_drop / "server_time.csv").write_text(
        "measured_at_utc,server_epoch,symbol\n"
        f"{measured.isoformat()},{int(measured.timestamp()) + 2 * 3600 + 3},BTCUSD\n")
    (drop / "a_cpi.csv").write_text("value_id,event_name,currency,importance,time_server,actual\n"
                                    "1,CPI m/m,USD,high,2026.03.17 14:30,0.4\n")  # really 12:30 UTC
    (drop / "b_utc.csv").write_text("value_id,event_name,currency,importance,time_utc\n"
                                    "2,FOMC,USD,high,2026-03-18T18:00:00Z\n")
    (drop / "c_broken.csv").write_text("when,what\nx,y\n")
    report = import_folder(drop, tmp_path / "macro", ServerClock("ny_close"), market_dir=market,
                           broker_folder=broker_drop, now=ts("2026-03-16 12:30"))
    assert report.files == 1 and sorted(n for n, _ in report.failed) == ["a_cpi.csv", "c_broken.csv"]
    assert "UTC+02:00" in dict(report.failed)["a_cpi.csv"]
    assert load_calendar(tmp_path / "macro")["value_id"].tolist() == ["2"]
    failed = sorted(p.name for p in (drop / "imported" / "failed").glob("*/*"))
    assert failed == ["a_cpi.csv", "a_cpi.csv.error.txt", "c_broken.csv", "c_broken.csv.error.txt"]
    assert [p.name for p in (drop / "imported").glob("2026*/*")] == ["b_utc.csv"]

    # With the right rule the same file goes in, at the right UTC time.
    (drop / "a_cpi.csv").write_text("value_id,event_name,currency,importance,time_server,actual\n"
                                    "1,CPI m/m,USD,high,2026.03.17 14:30,0.4\n")
    report = import_folder(drop, tmp_path / "macro", ServerClock("Europe/Athens"), market_dir=market,
                           broker_folder=broker_drop, now=ts("2026-03-16 12:31"))
    assert report.failed == [] and report.checks == 1
    calendar = load_calendar(tmp_path / "macro")
    assert calendar.set_index("value_id").loc["1", "time_utc"] == "2026-03-17T12:30:00.000Z"

    # Server times with no measurement to check them against are refused.
    (drop / "d.csv").write_text("value_id,event_name,currency,time_server\n3,PPI,USD,2026.03.19 14:30\n")
    report = import_folder(drop, tmp_path / "macro", ServerClock("Europe/Athens"), market_dir=tmp_path / "none",
                           broker_folder=None, now=ts("2026-03-16 12:32"))
    assert report.failed and "no server-time measurement" in report.failed[0][1]
