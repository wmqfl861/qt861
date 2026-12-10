"""Market state as it was knowable at a decision time.

The AI synthesis gets a compact snapshot of prices and derivatives at ``as_of``; a replay
gets exactly the same snapshot it would have got live. Only data that existed at
``as_of`` is used: a bar counts once it has closed, a futures statistic five minutes after
its timestamp, a funding rate at its settlement time.

:class:`MarketView` loads a time range once and then answers many ``snapshot(as_of)``
calls, which is what a replay needs; the live pipeline makes one view per run.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .store import INTERVALS, SeriesKey, load_bars, load_series

LOOKBACK = timedelta(days=35)
METRICS_DELAY = pd.Timedelta(minutes=5)
#: Older values are left out of a snapshot rather than shown as if current.
FRESH = pd.Timedelta(minutes=60)
#: A ratio of two prices (USDT basis, perpetual premium) uses closes of the same moment;
#: further apart than this, the price move in between would show up as a fake basis.
PAIR_TOLERANCE = pd.Timedelta(minutes=2)
FUNDING_STALE = pd.Timedelta(hours=24)
#: Share of a window the data must cover for a value over it to be given. A price feed
#: that stopped hours ago must not show a 4-hour return of 0.0 (both ends would be the
#: same old bar) or a "24-hour" volume that sums half a day: such values are left out.
WINDOW_COVERAGE = 0.95


def _pct(new: float | None, old: float | None) -> float | None:
    if new is None or old is None or not old or any(map(_nan, (new, old))):
        return None
    return round((new / old - 1) * 100, 3)


def _nan(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _round(value, digits: int = 4):
    if value is None or _nan(value):
        return None
    return round(float(value), digits)


class MarketView:
    def __init__(self, market_dir, instrument, start: datetime, end: datetime) -> None:
        self.instrument = instrument
        lo, hi = start - LOOKBACK, end + timedelta(minutes=1)
        price = instrument.research_price
        self.interval = price.get("interval", "1m")
        self.bars = load_bars(market_dir, source=price.get("source", "binance"),
                              market=price.get("market", "spot"), symbol=price["symbol"],
                              interval=self.interval, start=lo, end=hi)
        der = instrument.derivatives
        empty = pd.DataFrame()
        self.perp = empty
        self.funding = empty
        self.metrics = empty
        self.dvol = empty
        if der.get("binance_um_symbol"):
            symbol = der["binance_um_symbol"]
            self.perp = load_bars(market_dir, market="um", symbol=symbol, start=lo, end=hi)
            self.funding = load_series(SeriesKey("binance", "um", "fundingRate", symbol), market_dir,
                                       "calc_time", start=lo - timedelta(days=7), end=hi)
            self.metrics = load_series(SeriesKey("binance", "um", "metrics", symbol), market_dir,
                                       "create_time", start=lo, end=hi)
        #: Close values indexed by the time they became known. Live sync stores 1-minute
        #: series; history backfilled over REST is hourly. Both are read, and the hourly
        #: values fill the time before the first 1-minute value.
        self.dvol = self._layered(market_dir, ("deribit", "index", "dvol", der["deribit_dvol_currency"]),
                                  lo, hi) if der.get("deribit_dvol_currency") else self._close_series(empty, "1m")
        self.references = {}
        for ref in instrument.reference_prices:
            fine = ref.get("interval", "1m")
            self.references[f"{ref['source']}:{ref['symbol']}"] = self._layered(
                market_dir, (ref["source"], "spot", "klines", ref["symbol"]), lo, hi, fine=fine)
        self._closes = self._close_series(self.bars, self.interval)
        self._perp_closes = self._close_series(self.perp, "1m")

    @classmethod
    def _layered(cls, market_dir, parts: tuple, lo, hi, *, fine: str = "1m", coarse: str = "1h") -> pd.Series:
        series = cls._close_series(load_series(SeriesKey(*parts, fine), market_dir, "open_time",
                                               start=lo, end=hi), fine)
        if fine == coarse:
            return series
        filler = cls._close_series(load_series(SeriesKey(*parts, coarse), market_dir, "open_time",
                                               start=lo, end=hi), coarse)
        if len(series):
            filler = filler[filler.index < series.index[0]]
        if filler.empty:
            return series
        return pd.concat([filler, series]).sort_index() if len(series) else filler

    @staticmethod
    def _close_series(bars: pd.DataFrame, interval: str) -> pd.Series:
        """Close prices indexed by the time each bar became known (its close)."""
        if bars.empty:
            # A time index even when empty, so that slicing by a timestamp still works.
            return pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz="UTC"))
        known = bars["open_time"] + pd.Timedelta(INTERVALS[interval])
        return pd.Series(bars["close"].to_numpy(), index=pd.DatetimeIndex(known)).sort_index()

    def _paired(self, other: pd.Series, t: pd.Timestamp) -> tuple[float, float] | None:
        """Spot and ``other`` closes of one moment: the latest at which both have a close
        (each within :data:`PAIR_TOLERANCE` of it), not older than :data:`FRESH`."""
        spot, other = self._closes[:t], other[:t]
        if spot.empty or other.empty:
            return None
        when = min(spot.index[-1], other.index[-1])
        spot, other = spot[:when], other[:when]
        if (spot.empty or other.empty or t - when > FRESH or when - spot.index[-1] > PAIR_TOLERANCE
                or when - other.index[-1] > PAIR_TOLERANCE):
            return None
        return float(spot.iloc[-1]), float(other.iloc[-1])

    def price_at(self, as_of: datetime) -> float | None:
        closes = self._closes[: pd.Timestamp(as_of)]
        return float(closes.iloc[-1]) if len(closes) else None

    def snapshot(self, as_of: datetime) -> dict:
        t = pd.Timestamp(as_of)
        closes = self._closes[:t]
        out: dict = {"as_of": t.isoformat(), "instrument": self.instrument.code}
        if closes.empty:
            out["price"] = None
            out["note"] = "no exchange bars before as_of"
            return out
        last = float(closes.iloc[-1])
        age = t - closes.index[-1]
        out["price"] = _round(last, 2)
        out["price_age_minutes"] = _round(age.total_seconds() / 60, 1)

        def covered(delta: timedelta) -> bool:
            """Does the data reach far enough towards ``t`` for a window of this length?"""
            return age <= (1 - WINDOW_COVERAGE) * pd.Timedelta(delta)

        if not covered(timedelta(hours=4)):
            out["note"] = (f"exchange price is {age.total_seconds() / 60:.0f} min old: "
                           "values over windows it no longer covers are left out")

        def back(delta: timedelta) -> float | None:
            prior = closes[: t - pd.Timedelta(delta)]
            return float(prior.iloc[-1]) if len(prior) else None

        out["return_pct"] = {
            name: _pct(last, back(delta)) if covered(delta) else None
            for name, delta in (("4h", timedelta(hours=4)), ("1d", timedelta(days=1)),
                                ("3d", timedelta(days=3)), ("1w", timedelta(weeks=1)),
                                ("1m", timedelta(days=30)))
        }
        hourly = closes[t - pd.Timedelta(days=30):].resample("1h").last().dropna()
        rets = np.log(hourly).diff().dropna()
        out["realized_vol_annual_pct"] = {
            "1d": _round(rets[-24:].std(ddof=0) * math.sqrt(24 * 365) * 100, 2)
            if len(rets) >= 12 and covered(timedelta(days=1)) else None,
            "1w": _round(rets[-168:].std(ddof=0) * math.sqrt(24 * 365) * 100, 2)
            if len(rets) >= 48 and covered(timedelta(weeks=1)) else None,
        }

        def position(delta: timedelta) -> float | None:
            window = closes[t - pd.Timedelta(delta):]
            if not covered(delta) or not window.max() > window.min():
                return None
            return _round((last - window.min()) / (window.max() - window.min()), 3)

        out["range_position"] = {"1w": position(timedelta(days=7)), "1m": position(timedelta(days=30))}
        out["volume"] = self._volume(t)
        out["derivatives"] = self._derivatives(t)
        out["usd_reference"] = self._references(t)
        return out

    def _volume(self, t: pd.Timestamp) -> dict | None:
        bars = self.bars
        if bars.empty or "quote_volume" not in bars:
            return None
        step = pd.Timedelta(INTERVALS[self.interval])
        known = bars[bars["open_time"] + step <= t]
        recent = known[known["open_time"] >= t - pd.Timedelta(days=1)]
        month = known[known["open_time"] >= t - pd.Timedelta(days=30)]
        if recent.empty or month.empty:
            return None
        # 24-hour windows counted back from t (0 = the last 24 hours), so that every sum
        # covers a whole day; windows with missing bars (the start of the data, gaps) are
        # left out of the comparison.
        window = (t - (month["open_time"] + step)) // pd.Timedelta(days=1)
        grouped = month.groupby(window.to_numpy())["quote_volume"]
        sums, counts = grouped.sum(), grouped.count()
        whole = sums[(counts >= WINDOW_COVERAGE * (pd.Timedelta(days=1) / step)) & (sums > 0)]
        if 0 not in whole.index:
            # The last 24 hours are not (nearly) all there: their sums would be too small.
            return {"quote_volume_24h": None, "volume_z_vs_30d": None, "taker_buy_share_24h": None}
        baseline = whole.drop(0)
        last_day = float(recent["quote_volume"].sum())
        z = None
        if len(baseline) >= 10 and baseline.std(ddof=0) > 0:
            z = (last_day - baseline.mean()) / baseline.std(ddof=0)
        taker = None
        if "taker_buy_volume" in recent and recent["volume"].sum() > 0:
            taker = float(recent["taker_buy_volume"].sum() / recent["volume"].sum())
        return {"quote_volume_24h": _round(last_day, 0), "volume_z_vs_30d": _round(z, 2),
                "taker_buy_share_24h": _round(taker, 3)}

    def _derivatives(self, t: pd.Timestamp) -> dict:
        out: dict = {}
        if not self.funding.empty:
            known = self.funding[self.funding["calc_time"] <= t]
            if not known.empty and t - known["calc_time"].iloc[-1] > FUNDING_STALE:
                out["funding_note"] = f"latest funding rate is from {known['calc_time'].iloc[-1]}: stale, left out"
                known = known.iloc[0:0]
            if not known.empty:
                rate = float(known["last_funding_rate"].iloc[-1])
                week = known[known["calc_time"] > t - pd.Timedelta(days=7)]["last_funding_rate"]
                interval = known["funding_interval_hours"].iloc[-1]
                interval = float(interval) if pd.notna(interval) and interval else 8.0
                out["funding_rate"] = _round(rate, 6)
                out["funding_annual_pct"] = _round(rate * (24 / interval) * 365 * 100, 2)
                out["funding_7d_mean"] = _round(week.mean(), 6) if len(week) else None
        if not self.metrics.empty:
            known = self.metrics[self.metrics["create_time"] + METRICS_DELAY <= t]
            if not known.empty and t - known["create_time"].iloc[-1] > FRESH:
                known = known.iloc[0:0]
            if not known.empty:
                row = known.iloc[-1]
                oi = row.get("sum_open_interest_value")

                def oi_back(delta):
                    prior = known[known["create_time"] <= row["create_time"] - pd.Timedelta(delta)]
                    return float(prior["sum_open_interest_value"].iloc[-1]) if len(prior) else None

                out["open_interest_usd"] = _round(oi, 0)
                out["open_interest_change_pct"] = {
                    "1d": _pct(oi, oi_back(timedelta(days=1))), "1w": _pct(oi, oi_back(timedelta(weeks=1)))}
                out["top_trader_long_short_accounts"] = _round(row.get("count_toptrader_long_short_ratio"), 3)
                out["top_trader_long_short_positions"] = _round(row.get("sum_toptrader_long_short_ratio"), 3)
                out["all_accounts_long_short"] = _round(row.get("count_long_short_ratio"), 3)
                out["taker_buy_sell_ratio"] = _round(row.get("sum_taker_long_short_vol_ratio"), 3)
        if not self.perp.empty:
            pair = self._paired(self._perp_closes, t)
            if pair is not None:
                out["perp_premium_bps"] = _round((pair[1] / pair[0] - 1) * 1e4, 2)
        if not self.dvol.empty:
            dvol = self.dvol[:t]
            if len(dvol) and t - dvol.index[-1] <= FRESH:
                week = dvol[: t - pd.Timedelta(days=7)]
                out["dvol"] = _round(dvol.iloc[-1], 2)
                out["dvol_change_1w"] = _round(float(dvol.iloc[-1]) - float(week.iloc[-1]), 2) if len(week) else None
        return out

    def _references(self, t: pd.Timestamp) -> dict:
        out = {}
        for name, series in self.references.items():
            if series.empty:
                continue
            closes = series[:t]
            if len(closes) and (t - closes.index[-1]) <= FRESH:
                pair = self._paired(series, t)
                out[name] = {"price": _round(closes.iloc[-1], 2),
                             "usdt_basis_bps": _round((pair[0] / pair[1] - 1) * 1e4, 2) if pair else None}
        return out
