"""Prices for the evaluation: what happened after each decision, and what was known at it.

Time rules (plan, "时间纪律"):

* a signal trades at the open of the first exchange bar that starts at or after its entry
  moment: for a live row the later of its ``created_at`` (when it was written) and
  ``T + entry_delay``; for a replay row ``T`` plus a delay taken from the live record (see
  :mod:`qt861.backtest.report`). A return over horizon H runs from that open to the open
  H later;
* the price baselines (momentum, funding) and the market regime at T use only data that
  was known at T: bars that had closed, funding rates that had settled.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from ..market.store import INTERVALS, SeriesKey, load_series

RETURN_HORIZONS = {
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
    "1w": timedelta(days=7),
    "1m": timedelta(days=30),
}
MOMENTUM_LOOKBACKS = {"mom_1d": timedelta(days=1), "mom_1w": timedelta(days=7), "mom_1m": timedelta(days=30)}
#: A price more than this far from the wanted time is a data gap, not a price.
MAX_GAP = timedelta(hours=1)
FUNDING_STALE = timedelta(hours=24)
#: History loaded before the first decision for the regime thresholds.
WARMUP = timedelta(days=400)
REGIMES = ("trend", "range", "high_vol")
REGIME_NAMES = {"trend": "趋势", "range": "震荡", "high_vol": "高波动"}


def _ns(moment) -> int:
    return int(pd.Timestamp(moment).as_unit("ns").value)


def _index_ns(index) -> np.ndarray:
    """Nanoseconds since the epoch, whatever resolution pandas chose for the column."""
    return pd.DatetimeIndex(index).as_unit("ns").asi8


class PriceHistory:
    """Exchange bars of one instrument, loaded once for many evaluations."""

    def __init__(self, market_dir, instrument, start: datetime, end: datetime, *,
                 warmup: timedelta = WARMUP) -> None:
        price = instrument.research_price
        self.interval = price.get("interval", "1m")
        key = SeriesKey(price.get("source", "binance"), price.get("market", "spot"), "klines", price["symbol"],
                        self.interval)
        bars = load_series(key, market_dir, "open_time", start=start - warmup,
                           end=end + max(RETURN_HORIZONS.values()) + timedelta(days=2),
                           columns=["open_time", "open", "close"])
        bars = bars.dropna(subset=["open", "close"])
        width = pd.Timedelta(INTERVALS[self.interval])
        times = pd.DatetimeIndex(bars["open_time"])
        self.open_ns = _index_ns(times) if len(times) else np.array([], dtype="int64")
        self.close_ns = _index_ns(times + width) if len(times) else np.array([], dtype="int64")
        self.opens = bars["open"].to_numpy(dtype="float64")
        self.closes = bars["close"].to_numpy(dtype="float64")
        self.funding = pd.Series(dtype="float64")
        symbol = (instrument.derivatives or {}).get("binance_um_symbol")
        if symbol:
            frame = load_series(SeriesKey("binance", "um", "fundingRate", symbol), market_dir, "calc_time",
                                start=start - timedelta(days=30), end=end + timedelta(days=1))
            if not frame.empty and "last_funding_rate" in frame:
                self.funding = pd.Series(frame["last_funding_rate"].to_numpy(dtype="float64"),
                                         index=pd.DatetimeIndex(frame["calc_time"])).sort_index()
        self._regimes: pd.DataFrame | None = None

    @property
    def empty(self) -> bool:
        return len(self.open_ns) == 0

    def coverage(self) -> tuple[datetime | None, datetime | None]:
        if self.empty:
            return None, None
        return pd.Timestamp(self.open_ns[0], tz="UTC").to_pydatetime(), \
            pd.Timestamp(self.close_ns[-1], tz="UTC").to_pydatetime()

    # ------------------------------------------------------------------ prices

    def open_at_or_after(self, moments_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Open price and open time of the first bar starting at or after each moment."""
        idx = np.searchsorted(self.open_ns, moments_ns, side="left")
        ok = idx < len(self.open_ns)
        safe = np.where(ok, idx, 0)
        prices = np.where(ok, self.opens[safe] if len(self.opens) else np.nan, np.nan)
        times = np.where(ok, self.open_ns[safe] if len(self.open_ns) else 0, 0)
        gap = times - moments_ns
        bad = ~ok | (gap > MAX_GAP.total_seconds() * 1e9)
        return np.where(bad, np.nan, prices), np.where(bad, -1, times)

    def close_known_at(self, moments_ns: np.ndarray) -> np.ndarray:
        """Close of the last bar that had closed by each moment (NaN after a long gap)."""
        idx = np.searchsorted(self.close_ns, moments_ns, side="right") - 1
        ok = idx >= 0
        safe = np.where(ok, idx, 0)
        prices = np.where(ok, self.closes[safe] if len(self.closes) else np.nan, np.nan)
        known = np.where(ok, self.close_ns[safe] if len(self.close_ns) else 0, 0)
        stale = moments_ns - known > MAX_GAP.total_seconds() * 1e9
        return np.where(~ok | stale, np.nan, prices)

    @staticmethod
    def _entries(as_of: Sequence[datetime], entry_delay: timedelta | None,
                 entry_after: Sequence[datetime] | None) -> np.ndarray:
        if entry_after is not None:
            return np.array([_ns(t) for t in entry_after], dtype="int64")
        moments = np.array([_ns(t) for t in as_of], dtype="int64")
        return moments + int((entry_delay or timedelta(0)).total_seconds() * 1e9)

    def forward_returns(self, as_of: Sequence[datetime], *, entry_delay: timedelta | None = None,
                        entry_after: Sequence[datetime] | None = None,
                        horizons: dict[str, timedelta] = RETURN_HORIZONS) -> pd.DataFrame:
        """Log returns in basis points from the entry open to the open one horizon later.

        The entry is the first open at or after ``entry_after`` (one moment per decision)
        or, without it, ``as_of + entry_delay``."""
        entry_price, entry_time = self.open_at_or_after(self._entries(as_of, entry_delay, entry_after))
        out = {"entry_price": entry_price}
        for name, horizon in horizons.items():
            exit_price, _ = self.open_at_or_after(np.where(entry_time > 0, entry_time + int(horizon.total_seconds() * 1e9),
                                                           np.iinfo("int64").max // 2))
            with np.errstate(divide="ignore", invalid="ignore"):
                out[f"ret_{name}"] = np.log(exit_price / entry_price) * 1e4
        return pd.DataFrame(out)

    def path_returns(self, as_of: Sequence[datetime], offsets: dict[str, timedelta], *,
                     entry_delay: timedelta | None = None,
                     entry_after: Sequence[datetime] | None = None) -> pd.DataFrame:
        """Returns from the entry open to ``offset`` later (positive offsets) and from
        ``offset`` before the decision to the decision (negative offsets, known at T)."""
        moments = np.array([_ns(t) for t in as_of], dtype="int64")
        entry_price, entry_time = self.open_at_or_after(self._entries(as_of, entry_delay, entry_after))
        known_now = self.close_known_at(moments)
        out = {}
        for name, offset in offsets.items():
            step = int(offset.total_seconds() * 1e9)
            with np.errstate(divide="ignore", invalid="ignore"):
                if step >= 0:
                    later, _ = self.open_at_or_after(np.where(entry_time > 0, entry_time + step,
                                                              np.iinfo("int64").max // 2))
                    out[name] = np.log(later / entry_price) * 1e4
                else:
                    before = self.close_known_at(moments + step)
                    out[name] = np.log(known_now / before) * 1e4
        return pd.DataFrame(out)

    # --------------------------------------------------------------- baselines

    def baselines(self, as_of: Sequence[datetime]) -> pd.DataFrame:
        """Price factors known at each decision: momentum (log return, bps) and funding."""
        moments = np.array([_ns(t) for t in as_of], dtype="int64")
        now = self.close_known_at(moments)
        out = {}
        for name, lookback in MOMENTUM_LOOKBACKS.items():
            before = self.close_known_at(moments - int(lookback.total_seconds() * 1e9))
            with np.errstate(divide="ignore", invalid="ignore"):
                out[name] = np.log(now / before) * 1e4
        funding = np.full(len(moments), np.nan)
        if not self.funding.empty:
            index = _index_ns(self.funding.index)
            idx = np.searchsorted(index, moments, side="right") - 1
            ok = idx >= 0
            safe = np.where(ok, idx, 0)
            fresh = ok & (moments - index[safe] <= FUNDING_STALE.total_seconds() * 1e9)
            funding = np.where(fresh, self.funding.to_numpy()[safe], np.nan)
        out["funding"] = funding
        return pd.DataFrame(out)

    # ----------------------------------------------------------------- regimes

    def regime_table(self) -> pd.DataFrame:
        """Per UTC day, from data known at 00:00: 7-day volatility against its trailing
        one-year 80th percentile, and the 20-day move in units of daily volatility."""
        if self._regimes is not None:
            return self._regimes
        if self.empty:
            self._regimes = pd.DataFrame(columns=["vol_7d", "vol_threshold", "trend_z", "regime"])
            return self._regimes
        closes = pd.Series(self.closes, index=pd.to_datetime(self.close_ns, utc=True))
        hourly = closes.resample("1h", label="right", closed="right").last().dropna()
        daily = closes.resample("1D", label="right", closed="right").last().dropna()
        hourly_ret = np.log(hourly).diff()
        vol = hourly_ret.rolling(168, min_periods=96).std() * math.sqrt(24 * 365) * 100
        vol_daily = vol.reindex(daily.index, method="ffill")
        threshold = vol_daily.rolling(365, min_periods=60).quantile(0.8).shift(1)
        daily_ret = np.log(daily).diff()
        daily_vol = daily_ret.rolling(60, min_periods=20).std()
        trend_z = (np.log(daily / daily.shift(20))).abs() / (daily_vol * math.sqrt(20))
        table = pd.DataFrame({"vol_7d": vol_daily, "vol_threshold": threshold, "trend_z": trend_z})
        regime = np.where(table["vol_7d"] > table["vol_threshold"], "high_vol",
                          np.where(table["trend_z"] >= 1.0, "trend", "range"))
        regime = np.where(table["trend_z"].isna() & table["vol_threshold"].isna(), None, regime)
        table["regime"] = regime
        self._regimes = table
        return table

    def regimes(self, as_of: Sequence[datetime]) -> pd.Series:
        table = self.regime_table()
        if table.empty:
            return pd.Series([None] * len(as_of))
        index = _index_ns(table.index)
        moments = np.array([_ns(t) for t in as_of], dtype="int64")
        idx = np.searchsorted(index, moments, side="right") - 1
        values = table["regime"].to_numpy()
        return pd.Series([values[i] if i >= 0 else None for i in idx])
