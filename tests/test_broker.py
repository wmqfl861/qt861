from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qt861.config import load_instruments
from qt861.market.broker import (
    ServerClock,
    ServerTimeError,
    import_folder,
    latest_spec,
    read_server_time,
    verify_clock,
)
from qt861.market.calibrate import calibrate, cost_model
from qt861.market.snapshot import MarketView
from qt861.market.store import SeriesKey, load_bars, load_series, write_parquet

from conftest import ts

BTC = load_instruments(Path(__file__).parents[1] / "config")["BTC"]
POINT = 0.01
SPREAD_POINTS = 1500  # 15 USD


def exchange_bars(start: str, minutes: int, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = pd.date_range(ts(start), periods=minutes, freq="1min").astype("datetime64[ms, UTC]")
    close = 50_000 * np.exp(np.cumsum(rng.normal(0, 0.0008, minutes)))
    return pd.DataFrame({
        "open_time": times, "open": close, "high": close * 1.0005, "low": close * 0.9995,
        "close": close, "volume": 1.0, "quote_volume": close, "count": 10,
        "taker_buy_volume": 0.5, "taker_buy_quote_volume": close / 2,
    })


def store_exchange(market_dir: Path, bars: pd.DataFrame) -> None:
    key = SeriesKey("binance", "spot", "klines", "BTCUSDT", "1m")
    for day, part in bars.groupby(bars["open_time"].dt.strftime("%Y-%m-%d")):
        write_parquet(key.folder(market_dir) / f"{day}.parquet", part.reset_index(drop=True))


def epoch_ms(times: pd.Series) -> pd.Series:
    return (times - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)


def write_broker_export(folder: Path, bars: pd.DataFrame, offset_hours: int) -> None:
    """What the MT5 agent writes: server-time epoch seconds, bid-based bars, spread in points."""
    folder.mkdir(parents=True, exist_ok=True)
    server = bars["open_time"] + pd.Timedelta(hours=offset_hours)
    bid = bars["close"] - SPREAD_POINTS * POINT / 2
    pd.DataFrame({
        "time": epoch_ms(server) // 1000,
        "open": bid, "high": bid + 5, "low": bid - 5, "close": bid,
        "tick_volume": 30, "spread": SPREAD_POINTS, "real_volume": 0,
    }).to_csv(folder / "BTCUSD_M1_202601.csv", index=False)
    ticks = bars.iloc[::10]
    server_ms = epoch_ms(ticks["open_time"] + pd.Timedelta(hours=offset_hours))
    pd.DataFrame({"time_msc": server_ms, "bid": ticks["close"] - 7.5, "ask": ticks["close"] + 7.5,
                  "last": 0, "volume": 0, "flags": 6}).to_csv(folder / "BTCUSD_ticks_202601.csv", index=False)
    (folder / "BTCUSD_spec.json").write_text(json.dumps({"name": "BTCUSD", "point": POINT, "digits": 2}))
    measured = pd.Timestamp(bars["open_time"].iloc[-1])
    pd.DataFrame({
        "measured_at_utc": [measured.isoformat()],
        "server_epoch": [int((measured + pd.Timedelta(hours=offset_hours, seconds=3)).timestamp())],
        "symbol": ["BTCUSD"],
    }).to_csv(folder / "server_time.csv", index=False)


# ----------------------------------------------------------------- server time


def test_server_clock_rules():
    ny = ServerClock("ny_close")
    assert ny.offset_at(ts("2026-01-15 00:00")).total_seconds() == 2 * 3600
    assert ny.offset_at(ts("2026-07-15 00:00")).total_seconds() == 3 * 3600
    server = pd.Series(pd.to_datetime(["2026-01-15 02:00", "2026-07-15 03:00"]))
    assert ny.to_utc(server).tolist() == [pd.Timestamp("2026-01-15 00:00", tz="UTC"),
                                         pd.Timestamp("2026-07-15 00:00", tz="UTC")]
    assert ServerClock("+03:00").to_utc(server).iloc[0] == pd.Timestamp("2026-01-14 23:00", tz="UTC")
    with pytest.raises(KeyError):  # ZoneInfoNotFoundError is a KeyError
        ServerClock("Not/AZone")


def test_measured_offsets_must_agree_with_the_rule(tmp_path):
    path = tmp_path / "server_time.csv"
    winter = int(ts("2026-01-15 12:00").timestamp())
    path.write_text(
        "measured_at_utc,server_epoch,symbol\n"
        f"2026-01-15T12:00:00Z,{winter + 7200 + 4},BTCUSD\n"      # UTC+2, a 4 s old tick
        f"2026-01-15T13:00:00Z,{winter + 7200 - 9 * 3600 - 37 * 60},EURUSD\n"  # stale tick: ignored
    )
    measurements = read_server_time(path)
    checks = verify_clock(ServerClock("ny_close"), measurements)
    assert [c.ok for c in checks] == [True, True] and checks[1].stale
    with pytest.raises(ServerTimeError, match="UTC\\+03:00"):
        verify_clock(ServerClock("+03:00"), measurements)


# ---------------------------------------------------------------- import/calib


def test_import_and_calibrate_end_to_end(tmp_path):
    market_dir = tmp_path / "market"
    bars = exchange_bars("2026-01-12 00:00", 3 * 1440)
    store_exchange(market_dir, bars)
    drop = tmp_path / "imports" / "broker"
    write_broker_export(drop, bars, offset_hours=2)

    report = import_folder(drop, market_dir, ServerClock("ny_close"), now=ts("2026-01-16 00:00"))
    assert report.files == 3 and report.bars == 3 * 1440 and report.checks == 1
    assert [p.name for p in drop.glob("*.csv")] == ["server_time.csv"]  # the rest moved to imported/
    assert (market_dir / "broker/mt5/server_time.parquet").is_file()
    stored = load_bars(market_dir, source="broker", market="mt5", symbol="BTCUSD")
    assert stored["open_time"].iloc[0] == pd.Timestamp("2026-01-12 00:00", tz="UTC")
    assert latest_spec(market_dir, "BTCUSD")["point"] == POINT
    ticks = load_series(SeriesKey("broker", "mt5", "ticks", "BTCUSD"), market_dir, "time")
    assert len(ticks) == len(bars.iloc[::10])

    model = calibrate(market_dir, BTC, now=ts("2026-01-16 00:00"))
    assert model["best_lag_minutes"] == 0 and model["time_alignment_ok"]
    assert model["basis_bps"]["p50"] == pytest.approx(0, abs=0.01)  # mid = exchange price
    assert model["spread_bps"]["p50"] == pytest.approx(15 / 50_000 * 1e4, rel=0.2)
    assert model["enough_history"] is False
    cost = cost_model(market_dir, "BTC")
    assert cost["cost_bps_per_side"] == pytest.approx(model["tick_spread_bps"]["p50"] / 2 + 1, abs=1e-3)
    assert cost["source"].startswith("calibrated")


def test_wrong_server_time_shows_up_as_a_lag(tmp_path):
    market_dir = tmp_path / "market"
    bars = exchange_bars("2026-01-12 00:00", 2 * 1440, seed=3)
    store_exchange(market_dir, bars)
    drop = tmp_path / "drop"
    write_broker_export(drop, bars, offset_hours=3)  # the broker really runs UTC+3
    (drop / "server_time.csv").unlink()  # no measurement to stop the import
    import_folder(drop, market_dir, ServerClock("+02:00"))
    model = calibrate(market_dir, BTC)
    assert abs(model["best_lag_minutes"]) == 60 and model["time_alignment_ok"] is False


def test_cost_model_default_without_calibration(tmp_path):
    cost = cost_model(tmp_path, "BTC", default_bps=4)
    assert cost["cost_bps_per_side"] == 4 and cost["source"].startswith("default")


# --------------------------------------------------------------------- snapshot


def test_snapshot_uses_only_closed_bars(tmp_path):
    market_dir = tmp_path / "market"
    bars = exchange_bars("2026-01-01 00:00", 10 * 1440)
    store_exchange(market_dir, bars)
    as_of = ts("2026-01-08 12:00")
    view = MarketView(market_dir, BTC, as_of, as_of)
    snap = view.snapshot(as_of)
    closed = bars[bars["open_time"] + pd.Timedelta(minutes=1) <= pd.Timestamp(as_of)]
    assert snap["price"] == pytest.approx(round(float(closed["close"].iloc[-1]), 2))
    later = view.snapshot(ts("2026-01-08 12:00:30"))
    assert later["price"] == snap["price"]  # the 12:00 bar has not closed 30 s later
    assert set(snap["return_pct"]) == {"4h", "1d", "3d", "1w", "1m"}
    assert snap["return_pct"]["1m"] is None  # not enough history for a month
    assert snap["derivatives"] == {} and snap["usd_reference"] == {}


def test_snapshot_uses_hourly_backfill_before_live_minutes(tmp_path):
    market_dir = tmp_path / "market"
    store_exchange(market_dir, exchange_bars("2026-01-01 00:00", 10 * 1440))

    def series(start: str, periods: int, freq: str, value: float) -> pd.DataFrame:
        times = pd.date_range(ts(start), periods=periods, freq=freq).astype("datetime64[ms, UTC]")
        return pd.DataFrame({"open_time": times, "open": value, "high": value, "low": value, "close": value})

    hourly = SeriesKey("deribit", "index", "dvol", "BTC", "1h")
    write_parquet(hourly.folder(market_dir) / "2026-01.parquet", series("2026-01-01 00:00", 8 * 24 + 10, "1h", 45.0))
    minute = SeriesKey("deribit", "index", "dvol", "BTC", "1m")
    write_parquet(minute.folder(market_dir) / "2026-01.parquet", series("2026-01-08 10:00", 600, "1min", 50.0))
    reference = SeriesKey("coinbase", "spot", "klines", "BTC-USD", "1h")
    write_parquet(reference.folder(market_dir) / "2026-01.parquet", series("2026-01-01 00:00", 9 * 24, "1h", 50_000.0))
    view = MarketView(market_dir, BTC, ts("2026-01-08 06:00"), ts("2026-01-08 12:00"))
    early = view.snapshot(ts("2026-01-08 06:10"))
    assert early["derivatives"]["dvol"] == 45.0  # the hourly backfill: the 05:00 bar closed at 06:00
    assert early["usd_reference"]["coinbase:BTC-USD"]["price"] == 50_000.0
    late = view.snapshot(ts("2026-01-08 12:00"))
    assert late["derivatives"]["dvol"] == 50.0  # live 1-minute values take over
    assert late["derivatives"]["dvol_change_1w"] == 5.0


def test_basis_and_premium_compare_prices_of_one_moment(tmp_path):
    # Review L11: the latest spot close divided by an hourly reference close (or a
    # perpetual close synced every 5 minutes) mixed up to an hour of price moves into the
    # basis. Here the true basis and premium are 0 while the price trends.
    market_dir = tmp_path / "market"
    times = pd.date_range(ts("2026-01-01 00:00"), periods=10 * 1440, freq="1min").astype("datetime64[ms, UTC]")
    close = 50_000 * np.exp(np.arange(len(times)) * 0.0002)
    store_exchange(market_dir, pd.DataFrame({"open_time": times, "open": close, "high": close, "low": close,
                                             "close": close, "volume": 1.0, "quote_volume": close}))
    spot = pd.Series(close, index=times + pd.Timedelta(minutes=1))  # by close time
    hours = pd.date_range(ts("2026-01-01 00:00"), periods=10 * 24, freq="1h").astype("datetime64[ms, UTC]")
    hourly_close = spot.reindex(hours + pd.Timedelta(hours=1)).to_numpy()
    reference = SeriesKey("coinbase", "spot", "klines", "BTC-USD", "1h")
    write_parquet(reference.folder(market_dir) / "2026-01.parquet",
                  pd.DataFrame({"open_time": hours, "open": hourly_close, "high": hourly_close, "low": hourly_close,
                                "close": hourly_close}))
    # The perpetual trades at the spot price, but its last sync is 5 minutes old.
    perp = pd.DataFrame({"open_time": times, "open": close, "high": close, "low": close, "close": close,
                         "volume": 1.0, "quote_volume": close})
    as_of = ts("2026-01-08 12:45")
    perp = perp[perp["open_time"] + pd.Timedelta(minutes=1) <= pd.Timestamp(as_of) - pd.Timedelta(minutes=5)]
    perp_key = SeriesKey("binance", "um", "klines", "BTCUSDT", "1m")
    for day, part in perp.groupby(perp["open_time"].dt.strftime("%Y-%m-%d")):
        write_parquet(perp_key.folder(market_dir) / f"{day}.parquet", part.reset_index(drop=True))

    view = MarketView(market_dir, BTC, as_of, as_of)
    snap = view.snapshot(as_of)
    # The old way: 45 minutes of a 0.02 %/minute trend, about 90 bps of fake basis.
    assert snap["price"] / snap["usd_reference"]["coinbase:BTC-USD"]["price"] - 1 > 0.008
    assert snap["usd_reference"]["coinbase:BTC-USD"]["usdt_basis_bps"] == pytest.approx(0, abs=0.01)
    assert snap["derivatives"]["perp_premium_bps"] == pytest.approx(0, abs=0.01)
    # No spot close near the reference's last close: the basis is left out, not guessed.
    gap = pd.DataFrame({"open_time": times, "open": close, "high": close, "low": close, "close": close})
    gap = gap[(gap["open_time"] < pd.Timestamp(ts("2026-01-08 11:50"))) | (gap["open_time"] >= pd.Timestamp(ts("2026-01-08 12:10")))]
    view._closes = MarketView._close_series(gap, "1m")
    assert view.snapshot(as_of)["usd_reference"]["coinbase:BTC-USD"]["usdt_basis_bps"] is None


def test_volume_z_compares_whole_days(tmp_path):
    # Review: calendar-day sums put two partial days into the 30-day baseline, so a
    # steady volume read as z = 0.18 to 0.26.
    market_dir = tmp_path / "market"
    bars = exchange_bars("2026-01-01 00:00", 40 * 1440)
    bars["quote_volume"] = 1.0
    as_of = pd.Timestamp(ts("2026-02-05 12:00"))
    second_day = (bars["open_time"] >= as_of - pd.Timedelta(days=2)) & (bars["open_time"] < as_of - pd.Timedelta(days=1))
    bars.loc[second_day, "quote_volume"] = 2.0
    store_exchange(market_dir, bars)
    view = MarketView(market_dir, BTC, as_of.to_pydatetime(), as_of.to_pydatetime())
    volume = view.snapshot(as_of.to_pydatetime())["volume"]
    baseline = np.array([2880.0] + [1440.0] * 28)  # the 29 whole days before the last 24 hours
    assert volume["quote_volume_24h"] == 1440
    assert volume["volume_z_vs_30d"] == round((1440 - baseline.mean()) / baseline.std(), 2)
    # A steady volume has no z at all (no spread to compare with), not a positive one.
    bars["quote_volume"] = 1.0
    store_exchange(market_dir, bars)
    steady = MarketView(market_dir, BTC, as_of.to_pydatetime(), as_of.to_pydatetime())
    assert steady.snapshot(as_of.to_pydatetime())["volume"]["volume_z_vs_30d"] is None


# ------------------------------------------------------------ review fixes (L12)


def _write_measurements(folder: Path, rows: list[tuple[str, float]]) -> None:
    """``(measured_at, offset_hours)`` pairs as the agent writes them."""
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "measured_at_utc": [pd.Timestamp(ts(t)).isoformat() for t, _ in rows],
        "server_epoch": [int(ts(t).timestamp() + h * 3600 + 2) for t, h in rows],
        "symbol": ["BTCUSD"] * len(rows),
    }).to_csv(folder / "server_time.csv", index=False)


def test_old_odd_measurement_does_not_block_unrelated_imports(tmp_path):
    market_dir = tmp_path / "market"
    bars = exchange_bars("2026-01-12 00:00", 1440)
    drop = tmp_path / "drop"
    write_broker_export(drop, bars, offset_hours=2)
    # A bad reading in June (a broker restart), one at the March switch weekend
    # (a pre-switch tick: tolerated), and a good current one.
    _write_measurements(drop, [("2025-06-01 12:00", 1), ("2026-03-08 07:30", 2), ("2026-01-12 23:00", 2)])
    report = import_folder(drop, market_dir, ServerClock("ny_close"), now=ts("2026-01-13 00:00"))
    assert report.failed == [] and report.bars == 1440
    checks = ServerClock("ny_close").check(read_server_time(drop / "server_time.csv"))
    assert [c.ok for c in checks] == [False, True, True] and checks[1].near_switch

    # The same June reading does block a June file: those bars would be an hour off.
    june = exchange_bars("2025-06-01 00:00", 60)
    june_drop = tmp_path / "june"
    write_broker_export(june_drop, june, offset_hours=3)
    _write_measurements(june_drop, [("2026-01-12 23:00", 2)])
    (june_drop / "BTCUSD_spec.json").unlink()
    (june_drop / "BTCUSD_ticks_202601.csv").unlink()
    report = import_folder(june_drop, market_dir, ServerClock("ny_close"), now=ts("2026-01-13 00:00"))
    assert [name for name, _ in report.failed] == ["BTCUSD_M1_202601.csv"]
    assert "UTC+01:00" in report.failed[0][1]


def test_bad_file_is_set_aside_and_the_rest_imported(tmp_path):
    market_dir = tmp_path / "market"
    bars = exchange_bars("2026-01-12 00:00", 120)
    drop = tmp_path / "drop"
    write_broker_export(drop, bars, offset_hours=2)
    (drop / "AAA_M1_bad.csv").write_text("when,price\n1,2\n")  # sorts first
    report = import_folder(drop, market_dir, ServerClock("ny_close"), now=ts("2026-01-13 00:00"))
    assert [name for name, _ in report.failed] == ["AAA_M1_bad.csv"] and report.bars == 120
    failed = list((drop / "imported" / "failed").glob("*/AAA_M1_bad.csv*"))
    assert sorted(p.name for p in failed) == ["AAA_M1_bad.csv", "AAA_M1_bad.csv.error.txt"]
    assert "missing column" in report.describe()


def test_truncated_last_line_is_dropped(tmp_path):
    market_dir = tmp_path / "market"
    bars = exchange_bars("2026-01-12 00:00", 30)
    drop = tmp_path / "drop"
    write_broker_export(drop, bars, offset_hours=2)
    path = drop / "BTCUSD_M1_202601.csv"
    path.write_text(path.read_text() + "17672\n")  # the agent was still writing this line
    report = import_folder(drop, market_dir, ServerClock("ny_close"), now=ts("2026-01-13 00:00"))
    assert report.bars == 30
    folder = SeriesKey("broker", "mt5", "klines", "BTCUSD", "1m").folder(market_dir)
    assert [p.name for p in folder.glob("*.parquet")] == ["2026-01.parquet"]


def test_ticks_sharing_a_millisecond_are_all_kept(tmp_path):
    market_dir = tmp_path / "market"
    drop = tmp_path / "drop"
    _write_measurements(drop, [("2026-01-12 23:00", 2)])
    server_ms = int((ts("2026-01-12 10:00") + pd.Timedelta(hours=2)).timestamp() * 1000)
    pd.DataFrame({"time_msc": [server_ms, server_ms, server_ms, server_ms + 1],
                  "bid": [100.0, 100.5, 101.0, 101.5], "ask": [101.0, 101.5, 102.0, 102.5]}
                 ).to_csv(drop / "BTCUSD_ticks_1.csv", index=False)
    import_folder(drop, market_dir, ServerClock("ny_close"), now=ts("2026-01-13 00:00"))
    # Importing an overlapping export again adds nothing.
    pd.DataFrame({"time_msc": [server_ms, server_ms], "bid": [100.0, 100.5], "ask": [101.0, 101.5]}
                 ).to_csv(drop / "BTCUSD_ticks_2.csv", index=False)
    import_folder(drop, market_dir, ServerClock("ny_close"), now=ts("2026-01-13 00:00"))
    ticks = load_series(SeriesKey("broker", "mt5", "ticks", "BTCUSD"), market_dir, "time")
    assert ticks["bid"].tolist() == [100.0, 100.5, 101.0, 101.5]


def test_snapshot_leaves_out_windows_a_stale_price_does_not_cover(tmp_path):
    # Live run 2026-12-10: Binance REST was blocked and the newest bar was 688 minutes old.
    # The snapshot still showed a 4-hour return of 0.0 (both ends the same old bar), a
    # "1-day" return over 12.5 hours and a "24-hour" volume of half a day.
    market_dir = tmp_path / "market"
    store_exchange(market_dir, exchange_bars("2026-01-01 00:00", 40 * 1440))  # last close 02-10 00:00
    fresh_at, stale_at = ts("2026-02-10 00:01"), ts("2026-02-10 11:28")
    view = MarketView(market_dir, BTC, fresh_at, stale_at)
    fresh = view.snapshot(fresh_at)
    assert "note" not in fresh
    assert None not in fresh["return_pct"].values()
    assert None not in fresh["realized_vol_annual_pct"].values()
    assert fresh["volume"]["quote_volume_24h"] is not None
    stale = view.snapshot(stale_at)
    assert stale["price"] == fresh["price"] and stale["price_age_minutes"] == 688.0
    assert "688 min old" in stale["note"]
    # A window keeps its value only while the data covers 95 % of it: 688 minutes is
    # more than 5 % of a week, less than 5 % of 30 days.
    assert [k for k, v in stale["return_pct"].items() if v is not None] == ["1m"]
    assert stale["realized_vol_annual_pct"] == {"1d": None, "1w": None}
    assert stale["range_position"]["1w"] is None and stale["range_position"]["1m"] is not None
    assert stale["volume"] == {"quote_volume_24h": None, "volume_z_vs_30d": None, "taker_buy_share_24h": None}
