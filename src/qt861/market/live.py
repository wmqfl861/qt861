"""REST sync of recent market data: closes the gap between the archive and now.

The Binance archive ends yesterday (monthly files lag further). Everything after that
comes from public REST endpoints, polled by ``qt861 market sync`` or the scheduler:

* Binance spot and USD-M klines, funding rates, and the five futures statistics that
  make up the archive's ``metrics`` file (open interest and long/short ratios; the
  exchange keeps only the last 30 days of these, so the sync must keep running);
* Coinbase BTC-USD and Kraken XBTUSD candles, the US-dollar references for the
  USDT basis;
* the Deribit implied volatility index (DVOL).

Coinbase, Kraken and Deribit were checked against the live endpoints on 2026-12-10.
Binance REST answers HTTP 451 to the cloud research environment (restricted location),
so its parsers are tested against recorded response shapes; ``qt861 market sync`` on the
collection machine prints what each source returned.

Only closed bars are stored: a bar whose close time is after the fetch is dropped,
so stored history never contains a half-formed bar.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import pandas as pd

from ..clock import utc_now
from ..collect.base import FetchError
from .store import INTERVALS, SeriesKey, latest_time, load_series, merge_live

logger = logging.getLogger(__name__)

METRIC_ENDPOINTS = {
    # archive column: (endpoint, field)
    "sum_open_interest": ("openInterestHist", "sumOpenInterest"),
    "sum_open_interest_value": ("openInterestHist", "sumOpenInterestValue"),
    "count_toptrader_long_short_ratio": ("topLongShortAccountRatio", "longShortRatio"),
    "sum_toptrader_long_short_ratio": ("topLongShortPositionRatio", "longShortRatio"),
    "count_long_short_ratio": ("globalLongShortAccountRatio", "longShortRatio"),
    "sum_taker_long_short_vol_ratio": ("takerlongshortRatio", "buySellRatio"),
}
_DERIBIT_RESOLUTION = {"1s": "1", "1m": "60", "1h": "3600", "12h": "43200", "1d": "1D"}
_COINBASE_GRANULARITY = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "6h": 21600, "1d": 86400}
_KRAKEN_INTERVAL = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}


# ---------------------------------------------------------------------- parsers


def _ms(values) -> pd.Series:
    return pd.to_datetime(pd.to_numeric(pd.Series(values)), unit="ms", utc=True).astype(
        "datetime64[ms, UTC]"
    )


def parse_binance_klines(rows: list[list]) -> pd.DataFrame:
    """``/api/v3/klines`` and ``/fapi/v1/klines``: arrays of 12 values, prices as strings."""
    columns = (
        "open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
        "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
    )
    if not rows:
        return pd.DataFrame(columns=columns[:-1])
    frame = pd.DataFrame([list(r)[:12] for r in rows], columns=columns).drop(columns="ignore")
    frame["open_time"] = _ms(frame["open_time"])
    frame["close_time"] = _ms(frame["close_time"])
    for column in ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume",
                   "taker_buy_quote_volume"):
        frame[column] = pd.to_numeric(frame[column]).astype("float64")
    frame["count"] = pd.to_numeric(frame["count"]).astype("int64")
    return frame


def parse_binance_funding(rows: list[dict]) -> pd.DataFrame:
    """``/fapi/v1/fundingRate``: ``fundingTime`` and ``fundingRate`` per settlement."""
    if not rows:
        return pd.DataFrame(columns=["calc_time", "funding_interval_hours", "last_funding_rate"])
    frame = pd.DataFrame(rows)
    out = pd.DataFrame({
        "calc_time": _ms(frame["fundingTime"]),
        "last_funding_rate": pd.to_numeric(frame["fundingRate"]).astype("float64"),
    })
    out = out.sort_values("calc_time").reset_index(drop=True)
    gaps = out["calc_time"].diff().dt.total_seconds() / 3600
    out.insert(1, "funding_interval_hours", gaps.round().astype("float64"))
    return out


def parse_binance_metrics(responses: dict[str, list[dict]]) -> pd.DataFrame:
    """Combine the five ``/futures/data/*`` responses into the archive's metrics columns."""
    merged: pd.DataFrame | None = None
    for column, (endpoint, name) in METRIC_ENDPOINTS.items():
        rows = responses.get(endpoint) or []
        if not rows:
            continue
        part = pd.DataFrame(rows)
        part = pd.DataFrame({
            "create_time": _ms(part["timestamp"]),
            column: pd.to_numeric(part[name], errors="coerce").astype("float64"),
        }).drop_duplicates("create_time")
        merged = part if merged is None else merged.merge(part, on="create_time", how="outer")
    if merged is None:
        return pd.DataFrame(columns=["create_time", *METRIC_ENDPOINTS])
    for column in METRIC_ENDPOINTS:
        if column not in merged.columns:
            merged[column] = float("nan")
    return merged[["create_time", *METRIC_ENDPOINTS]].sort_values("create_time").reset_index(drop=True)


def parse_coinbase_candles(rows: list[list]) -> pd.DataFrame:
    """Coinbase Exchange candles: ``[time, low, high, open, close, volume]``, newest first."""
    columns = ["open_time", "open", "high", "low", "close", "volume"]
    if not rows:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame([list(r)[:6] for r in rows], columns=["t", "low", "high", "open", "close", "volume"])
    out = pd.DataFrame({
        "open_time": pd.to_datetime(pd.to_numeric(frame["t"]), unit="s", utc=True).astype("datetime64[ms, UTC]"),
        **{c: pd.to_numeric(frame[c]).astype("float64") for c in ("open", "high", "low", "close", "volume")},
    })
    return out[columns].sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)


def parse_kraken_ohlc(payload: dict) -> tuple[pd.DataFrame, int | None]:
    """Kraken ``/0/public/OHLC``: rows of ``[time, open, high, low, close, vwap, volume, count]``.

    Returns the frame and the ``last`` cursor. The final row is the still-open bar.
    """
    if payload.get("error"):
        raise FetchError(f"Kraken: {payload['error']}")
    result = payload.get("result") or {}
    last = result.get("last")
    rows = next((v for k, v in result.items() if k != "last"), [])
    columns = ["open_time", "open", "high", "low", "close", "vwap", "volume", "count"]
    if not rows:
        return pd.DataFrame(columns=columns), last
    frame = pd.DataFrame([list(r)[:8] for r in rows], columns=columns)
    frame["open_time"] = pd.to_datetime(pd.to_numeric(frame["open_time"]), unit="s", utc=True).astype(
        "datetime64[ms, UTC]")
    for column in ("open", "high", "low", "close", "vwap", "volume"):
        frame[column] = pd.to_numeric(frame[column]).astype("float64")
    frame["count"] = pd.to_numeric(frame["count"]).astype("int64")
    return frame, last


def parse_deribit_dvol(payload: dict) -> tuple[pd.DataFrame, int | None]:
    """Deribit ``get_volatility_index_data``: ``[[ms, open, high, low, close], ...]``."""
    if "error" in payload:
        raise FetchError(f"Deribit: {payload['error']}")
    result = payload.get("result") or {}
    rows = result.get("data") or []
    columns = ["open_time", "open", "high", "low", "close"]
    if not rows:
        return pd.DataFrame(columns=columns), result.get("continuation")
    frame = pd.DataFrame([list(r)[:5] for r in rows], columns=columns)
    frame["open_time"] = _ms(frame["open_time"])
    for column in columns[1:]:
        frame[column] = pd.to_numeric(frame[column]).astype("float64")
    return frame.sort_values("open_time").reset_index(drop=True), result.get("continuation")


# ------------------------------------------------------------------------- sync


def _align(moment: datetime, step: timedelta) -> datetime:
    """Round down to a multiple of ``step`` since the epoch (bar boundaries)."""
    seconds = step.total_seconds()
    if seconds <= 0 or seconds > 86400:
        return moment
    epoch = moment.timestamp()
    return datetime.fromtimestamp(epoch - epoch % seconds, tz=moment.tzinfo)


@dataclass
class SyncResult:
    series: str
    rows: int = 0
    requests: int = 0
    newest: str | None = None
    error: str | None = None
    #: A gap the source can no longer fill (it serves only recent data).
    note: str | None = None
    #: Bar times seen so far: pages that share a boundary bar count it once.
    _times: set = field(default_factory=set, repr=False, compare=False)

    def describe(self) -> str:
        if self.error:
            return f"FAIL  {self.series:<40} {self.error}"
        text = f"OK    {self.series:<40} {self.rows:>6} rows in {self.requests} request(s), newest {self.newest or '-'}"
        return f"{text}; {self.note}" if self.note else text

    def gap(self, start: datetime, end: datetime) -> None:
        self.note = f"GAP {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC: no longer served by the source"
        logger.warning("market sync %s: %s", self.series, self.note)


class LiveSync:
    def __init__(
        self,
        http,
        market_dir,
        settings,
        *,
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        self.http = http
        self.market_dir = market_dir
        self.settings = settings
        self._now = now
        self.bootstrap = timedelta(days=float(settings.get("market.live_bootstrap_days", 3)))

    def _api(self, name: str, default: str) -> str:
        return str(self.settings.get(f"market.{name}", default)).rstrip("/")

    def _json(self, url: str, params: dict) -> object:
        response = self.http.get(url, params={k: str(v) for k, v in params.items()})
        if response.status != 200:
            snippet = response.content[:200].decode("utf-8", "replace")
            raise FetchError(f"HTTP {response.status}: {snippet}", http_status=response.status)
        return json.loads(response.content)

    def _start(self, key: SeriesKey, time_col: str, step: timedelta) -> datetime:
        """Resume at the newest stored row, however long ago (a stop longer than the
        bootstrap window must not leave a silent gap); with nothing stored, go back the
        bootstrap window."""
        newest = latest_time(key, self.market_dir, time_col)
        if newest is None:
            return _align(self._now() - self.bootstrap, step)
        return newest.to_pydatetime() - step

    def _store(self, key: SeriesKey, frame: pd.DataFrame, time_col: str, result: SyncResult,
               step: timedelta | None) -> None:
        if frame.empty:
            return
        if step is not None:
            frame = frame[frame[time_col] + pd.Timedelta(step) <= pd.Timestamp(self._now())]
        merge_live(key, self.market_dir, frame, time_col, source_note=key.describe())
        if len(frame):
            result._times.update(frame[time_col])
            result.rows = len(result._times)
            # Pages can arrive newest first (Deribit): keep the newest of all of them.
            newest = frame[time_col].max()
            if result.newest is None or newest > pd.Timestamp(result.newest):
                result.newest = newest.isoformat()

    # ---------------------------------------------------------------- binance

    def binance_klines(self, market: str, symbol: str, interval: str = "1m",
                       start: datetime | None = None) -> SyncResult:
        key = SeriesKey("binance", market, "klines", symbol, interval)
        result = SyncResult(key.describe())
        step = INTERVALS[interval]
        if market == "spot":
            url = self._api("binance_spot_api", "https://api.binance.com") + "/api/v3/klines"
        else:
            url = self._api("binance_um_api", "https://fapi.binance.com") + "/fapi/v1/klines"
        cursor = start or self._start(key, "open_time", step)
        now = self._now()
        while cursor < now:
            rows = self._json(url, {"symbol": symbol, "interval": interval, "limit": 1000,
                                    "startTime": int(cursor.timestamp() * 1000)})
            result.requests += 1
            frame = parse_binance_klines(rows)  # type: ignore[arg-type]
            if frame.empty:
                break
            self._store(key, frame, "open_time", result, step)
            last = frame["open_time"].max().to_pydatetime()
            if last + step <= cursor:
                break
            cursor = last + step
            if len(frame) < 1000:
                break
        return result

    def binance_funding(self, symbol: str, start: datetime | None = None) -> SyncResult:
        key = SeriesKey("binance", "um", "fundingRate", symbol)
        result = SyncResult(key.describe())
        url = self._api("binance_um_api", "https://fapi.binance.com") + "/fapi/v1/fundingRate"
        cursor = start or self._start(key, "calc_time", timedelta(hours=8))
        rows = self._json(url, {"symbol": symbol, "limit": 1000,
                                "startTime": int(cursor.timestamp() * 1000)})
        result.requests += 1
        frame = parse_binance_funding(rows)  # type: ignore[arg-type]
        # Settlement times can sit a few milliseconds after the hour, as in the archive.
        frame = frame[frame["calc_time"] <= pd.Timestamp(self._now())]
        self._store(key, self._first_interval(key, frame), "calc_time", result, None)
        return result

    def _first_interval(self, key: SeriesKey, frame: pd.DataFrame) -> pd.DataFrame:
        """The first settlement of a response has no gap to measure inside it: take the gap
        to the stored settlement before it, so that a row fetched again keeps its interval."""
        if frame.empty or pd.notna(frame["funding_interval_hours"].iloc[0]):
            return frame
        first = frame["calc_time"].iloc[0]
        before = load_series(key, self.market_dir, "calc_time", start=(first - pd.Timedelta(days=2)).to_pydatetime(),
                             end=first.to_pydatetime())
        before = before[before["calc_time"] < first - pd.Timedelta(minutes=30)]
        if before.empty:
            return frame
        frame = frame.copy()
        gap = (first - before["calc_time"].iloc[-1]).total_seconds() / 3600
        frame.loc[frame.index[0], "funding_interval_hours"] = float(round(gap))
        return frame

    def binance_metrics(self, symbol: str, start: datetime | None = None) -> SyncResult:
        key = SeriesKey("binance", "um", "metrics", symbol)
        result = SyncResult(key.describe())
        base = self._api("binance_um_api", "https://fapi.binance.com") + "/futures/data/"
        now = self._now()
        # The exchange serves only the last 30 days of these statistics.
        resume = start or self._start(key, "create_time", timedelta(minutes=5))
        served = now - timedelta(days=29)
        if resume < served:
            result.gap(resume, served)
        cursor = max(resume, served)
        while cursor < now:
            end = min(cursor + timedelta(minutes=5 * 499), now)
            responses = {}
            for endpoint in sorted({e for e, _ in METRIC_ENDPOINTS.values()}):
                responses[endpoint] = self._json(base + endpoint, {
                    "symbol": symbol, "period": "5m", "limit": 500,
                    "startTime": int(cursor.timestamp() * 1000),
                    "endTime": int(end.timestamp() * 1000),
                })
                result.requests += 1
            frame = parse_binance_metrics(responses)  # type: ignore[arg-type]
            self._store(key, frame, "create_time", result, None)
            cursor = end + timedelta(minutes=5)
        return result

    # ------------------------------------------------------------- references

    def coinbase(self, product: str, interval: str = "1m", start: datetime | None = None) -> SyncResult:
        key = SeriesKey("coinbase", "spot", "klines", product, interval)
        result = SyncResult(key.describe())
        step = INTERVALS[interval]
        url = self._api("coinbase_api", "https://api.exchange.coinbase.com") + f"/products/{product}/candles"
        cursor = start or self._start(key, "open_time", step)
        now = self._now()
        while cursor < now:
            end = min(cursor + step * 300, now)
            rows = self._json(url, {"granularity": _COINBASE_GRANULARITY[interval],
                                    "start": cursor.isoformat(), "end": end.isoformat()})
            result.requests += 1
            self._store(key, parse_coinbase_candles(rows), "open_time", result, step)  # type: ignore[arg-type]
            cursor = end
        return result

    def kraken(self, pair: str, interval: str = "1m") -> SyncResult:
        key = SeriesKey("kraken", "spot", "klines", pair, interval)
        result = SyncResult(key.describe())
        step = INTERVALS[interval]
        url = self._api("kraken_api", "https://api.kraken.com") + "/0/public/OHLC"
        stored = latest_time(key, self.market_dir, "open_time") is not None
        since = self._start(key, "open_time", step)
        payload = self._json(url, {"pair": pair, "interval": _KRAKEN_INTERVAL[interval],
                                   "since": int(since.timestamp())})
        result.requests += 1
        frame, _ = parse_kraken_ohlc(payload)  # type: ignore[arg-type]
        # Kraken serves only the latest 720 bars, whatever ``since`` says. On the first run
        # that only means a shorter start; after a stop it is a hole in the stored series.
        if stored and len(frame) and frame["open_time"].min() > pd.Timestamp(since) + pd.Timedelta(step):
            result.gap(since, frame["open_time"].min().to_pydatetime())
        self._store(key, frame, "open_time", result, step)
        return result

    def deribit_dvol(self, currency: str, interval: str = "1m", start: datetime | None = None) -> SyncResult:
        key = SeriesKey("deribit", "index", "dvol", currency, interval)
        result = SyncResult(key.describe())
        url = self._api("deribit_api", "https://www.deribit.com") + "/api/v2/public/get_volatility_index_data"
        begin = start or self._start(key, "open_time", INTERVALS[interval])
        end = self._now()
        while end > begin:
            payload = self._json(url, {
                "currency": currency, "resolution": _DERIBIT_RESOLUTION[interval],
                "start_timestamp": int(begin.timestamp() * 1000),
                "end_timestamp": int(end.timestamp() * 1000),
            })
            result.requests += 1
            frame, continuation = parse_deribit_dvol(payload)  # type: ignore[arg-type]
            self._store(key, frame, "open_time", result, INTERVALS[interval])
            if not continuation or frame.empty:
                break
            next_end = datetime.fromtimestamp(int(continuation) / 1000, tz=begin.tzinfo)
            if next_end >= end:
                break
            end = next_end
        return result

    # ---------------------------------------------------------------- per instrument

    def sync_instrument(self, instrument, *, derivatives: bool = True,
                        references: bool = True) -> list[SyncResult]:
        """Everything the instrument file lists. One failing source never stops the others."""
        jobs: list[tuple[str, Callable[[], SyncResult]]] = []
        price = instrument.research_price
        if price.get("source") == "binance":
            jobs.append((f"binance {price.get('market', 'spot')} klines", lambda: self.binance_klines(
                price.get("market", "spot"), price["symbol"], price.get("interval", "1m"))))
        der = instrument.derivatives
        if derivatives and der.get("binance_um_symbol"):
            symbol = der["binance_um_symbol"]
            jobs.append(("binance um klines", lambda: self.binance_klines("um", symbol, "1m")))
            jobs.append(("binance funding", lambda: self.binance_funding(symbol)))
            jobs.append(("binance metrics", lambda: self.binance_metrics(symbol)))
        if derivatives and der.get("deribit_dvol_currency"):
            jobs.append(("deribit dvol", lambda: self.deribit_dvol(der["deribit_dvol_currency"])))
        if references:
            for ref in instrument.reference_prices:
                if ref.get("source") == "coinbase":
                    jobs.append(("coinbase", lambda ref=ref: self.coinbase(ref["symbol"])))
                elif ref.get("source") == "kraken":
                    jobs.append(("kraken", lambda ref=ref: self.kraken(ref["symbol"])))
        results = []
        for name, job in jobs:
            try:
                results.append(job())
            except Exception as exc:  # report and continue with the next source
                logger.warning("market sync %s failed: %s", name, exc)
                results.append(SyncResult(name, error=f"{type(exc).__name__}: {exc}"[:300]))
        return results
