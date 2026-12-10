from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from qt861.collect.http import HttpResponse
from qt861.config import Settings
from qt861.market.binance_archive import (
    ArchiveDataset,
    ArchiveDownloader,
    RemoteFile,
    list_files,
    parse_csv,
    plan,
)
from qt861.market.live import (
    LiveSync,
    parse_binance_funding,
    parse_binance_klines,
    parse_binance_metrics,
    parse_coinbase_candles,
    parse_deribit_dvol,
    parse_kraken_ohlc,
)
from qt861.market.store import (
    SeriesKey,
    compare_overlap,
    completed_bars,
    latest_time,
    load_bars,
    load_series,
    merge_live,
    resample_bars,
    write_parquet,
)

from conftest import response, ts

SPOT_1M = ArchiveDataset("spot", "klines", "BTCUSDT", "1m")
BASE = "https://archive.test"


def kline_line(open_ms: int, price: float, unit: int = 1) -> str:
    """One archive kline row; ``unit`` 1000 turns milliseconds into microseconds."""
    close_ms = open_ms + 59_999
    return (
        f"{open_ms * unit},{price},{price + 1},{price - 1},{price + 0.5},2.5,"
        f"{close_ms * unit + (unit - 1)},100.0,42,1.0,50.0,0"
    )


def minute_ms(text: str) -> int:
    return int(ts(text).timestamp() * 1000)


# --------------------------------------------------------------------- parsing


def test_kline_parser_handles_header_and_microseconds():
    plain = "\n".join(kline_line(minute_ms("2024-12-31 23:59") + i * 60_000, 100 + i) for i in range(2))
    micro = "\n".join(kline_line(minute_ms("2025-01-01 00:00") + i * 60_000, 200 + i, 1000) for i in range(2))
    header = ("open_time,open,high,low,close,volume,close_time,quote_volume,count,"
              "taker_buy_volume,taker_buy_quote_volume,ignore\n")
    a = parse_csv(SPOT_1M, plain)
    b = parse_csv(SPOT_1M, micro)
    c = parse_csv(ArchiveDataset("um", "klines", "BTCUSDT", "1m"), header + plain)
    assert a["open_time"].iloc[0] == pd.Timestamp("2024-12-31 23:59", tz="UTC")
    assert b["open_time"].iloc[0] == pd.Timestamp("2025-01-01 00:00", tz="UTC")
    assert b["close_time"].iloc[0] == pd.Timestamp("2025-01-01 00:00:59.999", tz="UTC")
    assert str(b["open_time"].dtype) == "datetime64[ms, UTC]"
    assert c.equals(a)
    assert list(a.columns)[-1] == "taker_buy_quote_volume" and a["count"].dtype == "int64"


def test_funding_metrics_and_aggtrades_parsers():
    funding = parse_csv(
        ArchiveDataset("um", "fundingRate", "BTCUSDT"),
        "calc_time,funding_interval_hours,last_funding_rate\n1577836800002,8,-0.000124\n",
    )
    assert funding["calc_time"].iloc[0] == pd.Timestamp("2020-01-01 00:00:00.002", tz="UTC")
    metrics = parse_csv(
        ArchiveDataset("um", "metrics", "BTCUSDT"),
        "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
        "sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        "2020-09-01 00:05:00,BTCUSDT,2,20,1.1,1.2,1.3,0.9\n"
        "2020-09-01 00:00:00,BTCUSDT,1,10,1.1,1.2,1.3,0.9\n"
        "2020-09-01 00:00:00,BTCUSDT,1,10,1.1,1.2,1.3,0.9\n",
    )
    assert len(metrics) == 2 and metrics["sum_open_interest"].tolist() == [1.0, 2.0]
    trades = parse_csv(
        ArchiveDataset("um", "aggTrades", "BTCUSDT"),
        "1,100.5,0.1,10,11,1577836800123,true\n2,100.6,0.2,12,12,1577836800456,false\n",
    )
    assert trades["is_buyer_maker"].tolist() == [True, False]
    assert str(trades["transact_time"].dtype) == "datetime64[us, UTC]"


def test_plan_prefers_monthly_files_and_fills_with_daily():
    monthly = [RemoteFile("k/BTCUSDT-1m-2026-10.zip", "2026-10")]
    daily = [RemoteFile(f"k/BTCUSDT-1m-2026-{m}-{d:02d}.zip", f"2026-{m}-{d:02d}")
             for m in ("10", "11") for d in (1, 2)]
    chosen = plan(SPOT_1M, monthly, daily, start=date(2026, 10, 1), end=date(2026, 11, 1))
    assert [f.period for f in chosen] == ["2026-10", "2026-11-01"]


def test_listing_follows_pagination():
    def page(keys, truncated, next_marker=None):
        body = "".join(f"<Contents><Key>{k}</Key><Size>10</Size></Contents>" for k in keys)
        marker = f"<NextMarker>{next_marker}</NextMarker>" if next_marker else ""
        return (
            '<?xml version="1.0"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            f"<IsTruncated>{'true' if truncated else 'false'}</IsTruncated>{marker}{body}</ListBucketResult>"
        )

    calls = []

    class Http:
        def get(self, url, params=None, headers=None):
            calls.append(dict(params))
            if "marker" not in params:
                return response(page(["p/X-1m-2026-01.zip", "p/X-1m-2026-01.zip.CHECKSUM"], True,
                                     "p/X-1m-2026-01.zip.CHECKSUM"))
            return response(page(["p/X-1m-2026-02.zip"], False))

    found = list_files(Http(), BASE, "p/")
    assert [f.period for f in found] == ["2026-01", "2026-02"]
    assert calls[1]["marker"] == "p/X-1m-2026-01.zip.CHECKSUM"


# ------------------------------------------------------------------- download


class ArchiveHttp:
    """A fake archive: zips with CHECKSUM files, plus the S3 listing."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.bad_checksum: set[str] = set()

    def add(self, key: str, csv_text: str) -> None:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr(key.rsplit("/", 1)[-1].replace(".zip", ".csv"), csv_text)
        data = buffer.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        if key in self.bad_checksum:
            digest = "0" * 64
        self.files[key] = data
        self.files[key + ".CHECKSUM"] = f"{digest}  {key.rsplit('/', 1)[-1]}".encode()

    def get(self, url, params=None, headers=None):
        if params and "prefix" in params:
            keys = sorted(k for k in self.files if k.startswith(params["prefix"]))
            body = "".join(f"<Contents><Key>{k}</Key><Size>1</Size></Contents>" for k in keys)
            return response('<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                            f"<IsTruncated>false</IsTruncated>{body}</ListBucketResult>")
        key = url[len(BASE) + 1:]
        if key not in self.files:
            return HttpResponse(404, {}, b"<Error/>", url)
        return HttpResponse(200, {}, self.files[key], url)

    def download(self, url, dest: Path):
        key = url[len(BASE) + 1:]
        if key not in self.files:
            return 404, None
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.files[key])
        return 200, hashlib.sha256(self.files[key]).hexdigest()


def _month_csv(first: str, days: int) -> str:
    start = minute_ms(first)
    return "\n".join(kline_line(start + i * 3_600_000, 100) for i in range(days * 24))


def test_downloader_end_to_end(tmp_path):
    http = ArchiveHttp()
    monthly = "data/spot/monthly/klines/BTCUSDT/1m/"
    daily = "data/spot/daily/klines/BTCUSDT/1m/"
    http.add(monthly + "BTCUSDT-1m-2026-10.zip", _month_csv("2026-10-01 00:00", 31))
    for day in (1, 2):
        http.add(daily + f"BTCUSDT-1m-2026-11-{day:02d}.zip", _month_csv(f"2026-11-{day:02d} 00:00", 1))
    http.bad_checksum.add(daily + "BTCUSDT-1m-2026-11-03.zip")
    http.add(daily + "BTCUSDT-1m-2026-11-03.zip", _month_csv("2026-11-03 00:00", 1))

    clock = [ts("2026-11-04 08:00")]
    downloader = ArchiveDownloader(lambda: http, tmp_path, download_url=BASE, list_url=BASE,
                                   workers=2, now=lambda: clock[0])
    report = downloader.sync(SPOT_1M, start=date(2026, 10, 1))
    assert report.downloaded == 3 and report.failed == ["BTCUSDT-1m-2026-11-03.zip"]
    folder = tmp_path / "binance/spot/klines/BTCUSDT/1m"
    assert sorted(p.name for p in folder.glob("*.parquet")) == [
        "2026-10.parquet", "2026-11-01.parquet", "2026-11-02.parquet"]
    assert not list((tmp_path / ".download").rglob("*.zip"))  # raw zips are not kept

    again = downloader.sync(SPOT_1M, start=date(2026, 10, 1))
    assert again.skipped == 3 and again.downloaded == 0

    # Review: with --verify, one CHECKSUM that cannot be fetched stopped the whole run.
    # It is noted and the run goes on; a file whose checksum changed is fetched again.
    del http.files[daily + "BTCUSDT-1m-2026-11-01.zip.CHECKSUM"]
    http.add(daily + "BTCUSDT-1m-2026-11-02.zip", _month_csv("2026-11-02 00:00", 1) + "\n")
    verified = downloader.sync(SPOT_1M, start=date(2026, 10, 1), verify=True)
    assert verified.unverified == ["BTCUSDT-1m-2026-11-01.zip"] and "NOT VERIFIED" in verified.describe()
    assert verified.downloaded == 1 and verified.skipped == 2

    # The monthly file for November appears: it replaces the daily files.
    clock[0] = ts("2026-12-08 08:00")
    http.add(monthly + "BTCUSDT-1m-2026-11.zip", _month_csv("2026-11-01 00:00", 30))
    report = downloader.sync(SPOT_1M, start=date(2026, 10, 1))
    assert report.downloaded == 1
    assert sorted(p.name for p in folder.glob("*.parquet")) == ["2026-10.parquet", "2026-11.parquet"]
    bars = load_bars(tmp_path, start=ts("2026-10-31 22:00"), end=ts("2026-11-01 02:00"))
    assert len(bars) == 4


def test_daily_only_metrics_are_merged_per_finished_month(tmp_path):
    http = ArchiveHttp()
    prefix = "data/futures/um/daily/metrics/BTCUSDT/"
    header = ("create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
              "sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n")
    for day in range(1, 31):
        http.add(prefix + f"BTCUSDT-metrics-2020-09-{day:02d}.zip",
                 header + f"2020-09-{day:02d} 00:00:00,BTCUSDT,1,1,1,1,1,1\n")
    http.add(prefix + "BTCUSDT-metrics-2020-10-01.zip", header + "2020-10-01 00:00:00,BTCUSDT,2,2,2,2,2,2\n")
    downloader = ArchiveDownloader(lambda: http, tmp_path, download_url=BASE, list_url=BASE,
                                   now=lambda: ts("2020-10-02 12:00"))
    report = downloader.sync(ArchiveDataset("um", "metrics", "BTCUSDT"), start=date(2020, 9, 1))
    assert report.merged_months == ["2020-09"]
    folder = tmp_path / "binance/um/metrics/BTCUSDT"
    assert sorted(p.name for p in folder.glob("*.parquet")) == ["2020-09.parquet", "2020-10-01.parquet"]
    assert downloader.sync(ArchiveDataset("um", "metrics", "BTCUSDT"), start=date(2020, 9, 1)).downloaded == 0


# ------------------------------------------------------------------------ store


def _bars(start: str, n: int, price: float = 100.0) -> pd.DataFrame:
    times = pd.date_range(ts(start), periods=n, freq="1min").astype("datetime64[ms, UTC]")
    return pd.DataFrame({"open_time": times, "open": price, "high": price + 1, "low": price - 1,
                         "close": price, "volume": 1.0})


def test_archive_rows_win_over_live_rows(tmp_path):
    key = SeriesKey("binance", "spot", "klines", "BTCUSDT", "1m")
    write_parquet(key.folder(tmp_path) / "2026-12-08.parquet", _bars("2026-12-08 23:58", 2, 100))
    merge_live(key, tmp_path, _bars("2026-12-08 23:59", 3, 200), "open_time", source_note="t")
    merge_live(key, tmp_path, _bars("2026-12-09 00:01", 1, 300), "open_time", source_note="t")
    bars = load_bars(tmp_path)
    assert bars["close"].tolist() == [100, 100, 200, 300]
    assert latest_time(key, tmp_path, "open_time") == pd.Timestamp("2026-12-09 00:01", tz="UTC")
    assert compare_overlap(key, tmp_path, "open_time", ["close"])["close"] == pytest.approx(1.0)
    assert len(completed_bars(bars, ts("2026-12-09 00:01"), "1m")) == 3  # 00:01 is still open
    four = resample_bars(_bars("2026-12-09 00:00", 240 * 2), "4h")
    assert len(four) == 2 and four["volume"].tolist() == [240.0, 240.0]


# ------------------------------------------------------------------------- live


def test_live_parsers():
    k = parse_binance_klines([[1733702400000, "100.1", "101", "99", "100.5", "3.2", 1733702459999,
                               "320", 17, "1.5", "150", "0"]])
    assert k["open_time"].iloc[0] == pd.Timestamp("2024-12-09 00:00", tz="UTC") and k["count"].iloc[0] == 17
    f = parse_binance_funding([
        {"symbol": "BTCUSDT", "fundingTime": 1733702400001, "fundingRate": "0.0001", "markPrice": "1"},
        {"symbol": "BTCUSDT", "fundingTime": 1733731200000, "fundingRate": "-0.0002", "markPrice": "1"},
    ])
    assert f["funding_interval_hours"].tolist()[1] == 8.0 and f["last_funding_rate"].iloc[1] == -0.0002
    m = parse_binance_metrics({
        "openInterestHist": [{"sumOpenInterest": "10", "sumOpenInterestValue": "1000", "timestamp": 1733702400000}],
        "takerlongshortRatio": [{"buySellRatio": "1.5", "timestamp": 1733702400000},
                                {"buySellRatio": "0.5", "timestamp": 1733702700000}],
    })
    assert len(m) == 2 and m["sum_open_interest"].iloc[0] == 10 and pd.isna(m["sum_open_interest"].iloc[1])
    c = parse_coinbase_candles([[1733702460, 99, 101, 100, 100.5, 2], [1733702400, 98, 100, 99, 99.5, 1]])
    assert c["open"].tolist() == [99, 100]
    kr, last = parse_kraken_ohlc({"error": [], "result": {"XXBTZUSD": [
        [1733702400, "100", "101", "99", "100.5", "100.2", "3", 12]], "last": 1733702400}})
    assert kr["vwap"].iloc[0] == 100.2 and last == 1733702400
    d, cont = parse_deribit_dvol({"result": {"data": [[1733702460000, 50, 51, 49, 50.5],
                                                       [1733702400000, 49, 50, 48, 49.5]], "continuation": None}})
    assert d["open_time"].is_monotonic_increasing and cont is None


def test_live_sync_stores_only_closed_bars_and_resumes(tmp_path):
    now = ts("2026-12-09 00:03:30")
    calls = []

    def handler(url, params, headers):
        calls.append(params)
        start = int(params["startTime"])
        rows = []
        t = -(-start // 60_000) * 60_000  # the exchange starts at the next bar boundary
        while t <= int(now.timestamp() * 1000):
            rows.append([t, "1", "2", "0.5", "1.5", "3", t + 59_999, "4", 5, "1", "2", "0"])
            t += 60_000
        return response(rows)

    from conftest import FakeHttp

    sync = LiveSync(FakeHttp(handler), tmp_path, Settings({"market": {"live_bootstrap_days": 0.002}}),
                    now=lambda: now)
    result = sync.binance_klines("spot", "BTCUSDT")
    bars = load_bars(tmp_path)
    assert bars["open_time"].max() == pd.Timestamp("2026-12-09 00:02", tz="UTC")  # 00:03 still open
    assert result.rows == len(bars)
    sync.binance_klines("spot", "BTCUSDT")
    assert int(calls[-1]["startTime"]) == int(ts("2026-12-09 00:01").timestamp() * 1000)


def test_live_sync_resumes_from_the_newest_row_after_a_long_stop(tmp_path):
    # Review: after a stop longer than live_bootstrap_days the sync restarted at the
    # bootstrap floor and left a silent gap.
    from conftest import FakeHttp

    calls = []

    def handler(url, params, headers):
        calls.append(params)
        start = int(params["startTime"])
        t = -(-start // 60_000) * 60_000
        rows = [[t + i * 60_000, "1", "2", "0.5", "1.5", "3", t + i * 60_000 + 59_999, "4", 5, "1", "2", "0"]
                for i in range(3)]
        return response(rows)

    clock = {"now": ts("2026-12-01 00:05")}
    sync = LiveSync(FakeHttp(handler), tmp_path, Settings({"market": {"live_bootstrap_days": 3}}),
                    now=lambda: clock["now"])
    sync.binance_klines("spot", "BTCUSDT")
    assert int(calls[0]["startTime"]) == int(ts("2026-11-28 00:05").timestamp() * 1000)  # first run: 3 days back
    clock["now"] = ts("2026-12-09 00:00")  # eight days later
    calls.clear()
    sync.binance_klines("spot", "BTCUSDT")
    assert int(calls[0]["startTime"]) == int(ts("2026-11-28 00:06").timestamp() * 1000)


def test_live_metrics_report_a_gap_they_cannot_fill(tmp_path):
    from conftest import FakeHttp

    key = SeriesKey("binance", "um", "metrics", "BTCUSDT")
    old = pd.DataFrame({"create_time": pd.to_datetime(["2026-10-01 00:00"], utc=True).astype("datetime64[ms, UTC]"),
                        "sum_open_interest": [1.0]})
    write_parquet(key.live_folder(tmp_path) / "2026-10-01.parquet", old)
    sync = LiveSync(FakeHttp(lambda *a: response([])), tmp_path, Settings({}), now=lambda: ts("2026-12-09 00:00"))
    result = sync.binance_metrics("BTCUSDT")
    assert result.note and result.note.startswith("GAP 2026-09-30 23:55 to 2026-11-10 00:00")
    assert "GAP" in result.describe()


def test_live_funding_keeps_the_interval_of_a_refetched_row(tmp_path):
    # Review: the first row of each response had no interval and overwrote the stored one.
    from conftest import FakeHttp

    def settlement(hour: str, rate: str) -> dict:
        return {"symbol": "BTCUSDT", "fundingTime": int(ts(hour).timestamp() * 1000), "fundingRate": rate}

    responses = [
        [settlement("2026-12-08 00:00", "0.0001"), settlement("2026-12-08 08:00", "0.0002"),
         settlement("2026-12-08 16:00", "0.0003")],
        [settlement("2026-12-08 08:00", "0.0002"), settlement("2026-12-08 16:00", "0.0003"),
         settlement("2026-12-09 00:00", "0.0004")],
    ]
    clock = {"now": ts("2026-12-08 16:01")}
    sync = LiveSync(FakeHttp(lambda *a: response(responses.pop(0))), tmp_path, Settings({}),
                    now=lambda: clock["now"])
    sync.binance_funding("BTCUSDT")
    clock["now"] = ts("2026-12-09 00:01")
    sync.binance_funding("BTCUSDT")
    stored = load_series(SeriesKey("binance", "um", "fundingRate", "BTCUSDT"), tmp_path, "calc_time")
    intervals = stored["funding_interval_hours"]
    assert pd.isna(intervals.iloc[0])  # nothing stored before the first settlement
    assert intervals.iloc[1:].tolist() == [8.0, 8.0, 8.0]


def test_sync_instrument_isolates_failures(tmp_path):
    from qt861.config import load_instruments

    from conftest import FakeHttp

    instrument = load_instruments(Path(__file__).parents[1] / "config")["BTC"]

    def handler(url, params, headers):
        if "coinbase" in url:
            return response({"message": "boom"}, status=500)
        if "kraken" in url:
            return response({"error": [], "result": {"XXBTZUSD": [], "last": 0}})
        if "deribit" in url:
            return response({"result": {"data": [], "continuation": None}})
        return response([])

    sync = LiveSync(FakeHttp(handler), tmp_path, Settings({}), now=lambda: ts("2026-12-09 00:00"))
    results = sync.sync_instrument(instrument)
    failed = [r for r in results if r.error]
    assert len(failed) == 1 and "HTTP 500" in failed[0].error
    assert len(results) == 7
    assert json.dumps([r.describe() for r in results])
    assert timedelta(days=3) == sync.bootstrap


def test_trades_sharing_a_millisecond_are_all_kept(tmp_path):
    # Review: aggTrades were de-duplicated on transact_time, which drops trades of one
    # millisecond; they are told apart by agg_trade_id.
    key = SeriesKey("binance", "um", "aggTrades", "BTCUSDT")
    moment = pd.Timestamp("2026-12-09 10:00:00.123", tz="UTC")
    trades = pd.DataFrame({"agg_trade_id": [1, 2, 3, 3], "price": [100.0, 100.5, 101.0, 101.0],
                           "quantity": [1.0, 2.0, 3.0, 3.0],
                           "transact_time": [moment, moment, moment + pd.Timedelta(milliseconds=1),
                                             moment + pd.Timedelta(milliseconds=1)]})
    write_parquet(key.folder(tmp_path) / "2026-12-09.parquet", trades)
    stored = load_series(key, tmp_path, "transact_time")
    assert stored["agg_trade_id"].tolist() == [1, 2, 3]  # the repeated trade 3 once, both of 10:00:00.123


# ------------------------------------------------- live run on real data, 2026-12-10


def test_live_sync_reports_the_newest_bar_when_pages_come_newest_first(tmp_path):
    # Deribit pages back from the newest bar; the summary showed the newest time of the
    # last (oldest) page: "newest 12-07 16:47" for data that reached 12-10 11:26.
    from conftest import FakeHttp

    def page(start: str, count: int, continuation: str | None) -> dict:
        first = minute_ms(start)
        rows = [[first + i * 60_000, 50, 51, 49, 50.5] for i in range(count)]
        return {"result": {"data": rows, "continuation": minute_ms(continuation) if continuation else None}}

    pages = [page("2026-12-09 23:00", 60, "2026-12-09 23:00"), page("2026-12-09 22:00", 61, None)]
    sync = LiveSync(FakeHttp(lambda *a: response(pages.pop(0))), tmp_path, Settings({}),
                    now=lambda: ts("2026-12-10 00:00"))
    result = sync.deribit_dvol("BTC", start=ts("2026-12-09 22:00"))
    assert result.requests == 2
    assert result.newest == "2026-12-09T23:59:00+00:00"
    assert result.rows == 120  # 22:00 to 23:59: the 23:00 bar both pages hold counts once


def test_live_sync_counts_a_bar_two_pages_share_once(tmp_path):
    # Coinbase includes both ends of a page, so pages share their boundary bar: the run
    # reported 4,334 rows for 4,320 stored bars.
    from conftest import FakeHttp

    def handler(url, params, headers):
        start, t = pd.Timestamp(params["start"]), pd.Timestamp(params["end"])
        rows = []
        while t >= start:  # newest first, both ends included
            rows.append([int(t.timestamp()), 99, 101, 100, 100.5, 2])
            t -= pd.Timedelta(minutes=1)
        return response(rows)

    sync = LiveSync(FakeHttp(handler), tmp_path, Settings({}), now=lambda: ts("2026-12-10 00:00"))
    result = sync.coinbase("BTC-USD", start=ts("2026-12-09 14:00"))
    stored = load_series(SeriesKey("coinbase", "spot", "klines", "BTC-USD", "1m"), tmp_path, "open_time")
    assert result.requests == 2
    assert result.rows == len(stored) == 600


def test_kraken_first_run_is_not_reported_as_a_gap(tmp_path):
    # Kraken serves only its latest 720 bars. The first sync reported a GAP back to the
    # bootstrap start although nothing had been stored, so nothing was missing.
    from conftest import FakeHttp

    clock = {"now": ts("2026-12-10 12:00")}

    def handler(url, params, headers):
        last = pd.Timestamp(clock["now"]) - pd.Timedelta(minutes=1)
        rows = [[int((last - pd.Timedelta(minutes=i)).timestamp()), "100", "101", "99", "100.5", "100.2", "3", 12]
                for i in range(719, -1, -1)]
        return response({"error": [], "result": {"XXBTZUSD": rows, "last": int(last.timestamp())}})

    sync = LiveSync(FakeHttp(handler), tmp_path, Settings({}), now=lambda: clock["now"])
    first = sync.kraken("XBTUSD")
    assert first.note is None and first.rows == 720
    clock["now"] = ts("2026-12-11 12:00")  # after a day's stop the bars in between are gone
    later = sync.kraken("XBTUSD")
    assert later.note and later.note.startswith("GAP 2026-12-10 11:58 to 2026-12-11 00:00")
