"""Spread model: how the broker's MT5 quotes differ from exchange prices.

Plan, stage 2: export at least six months of the broker's 1-minute bars, ticks and symbol
spec, align them with exchange prices, and measure the spread, the basis (broker minus
exchange), how both behave in fast markets, and weekend gaps. The result is a cost model
the backtest uses (``cost_model``) and a check that server time was converted correctly
(the return cross-correlation must peak at lag 0; a peak at 60 minutes means the
server-time rule is off by an hour).
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..clock import utc_now
from .broker import BROKER_SOURCE, broker_key, latest_spec
from .store import load_bars, load_series

QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
SMALL_LAGS = tuple(range(-5, 6))
HOUR_LAGS = (-180, -120, -60, 60, 120, 180)


def _quantiles(values: pd.Series) -> dict:
    values = values.dropna()
    if values.empty:
        return {}
    out = {f"p{int(q * 100):02d}": float(values.quantile(q)) for q in QUANTILES}
    out.update(mean=float(values.mean()), std=float(values.std(ddof=0)), n=int(len(values)))
    return out


def _hour_of_week(times: pd.Series) -> pd.Series:
    return times.dt.day_of_week * 24 + times.dt.hour


def _half_life(series: pd.Series) -> float | None:
    """Mean-reversion half-life in minutes from an AR(1) fit on consecutive minutes."""
    values = series.dropna()
    if len(values) < 100:
        return None
    x, y = values.iloc[:-1].to_numpy(), values.iloc[1:].to_numpy()
    x = x - x.mean()
    y = y - y.mean()
    denom = float((x * x).sum())
    if denom == 0:
        return None
    phi = float((x * y).sum()) / denom
    if not 0 < phi < 1:
        return None
    return -math.log(2) / math.log(phi)


def lag_profile(broker_ret: pd.Series, exchange_ret: pd.Series) -> dict[int, float]:
    """Correlation of broker returns with exchange returns shifted by ``lag`` minutes.

    Both series are indexed by minute. A positive best lag means broker prices trail the
    exchange by that many minutes (or the time conversion is late by that much).
    """
    out = {}
    for lag in SMALL_LAGS + HOUR_LAGS:
        shifted = exchange_ret.copy()
        shifted.index = shifted.index + pd.Timedelta(minutes=lag)
        joined = pd.concat([broker_ret, shifted], axis=1, join="inner").dropna()
        if len(joined) > 30:
            out[lag] = float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))
    return out


def calibrate(
    market_dir: Path,
    instrument,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    broker: str = "mt5",
    slippage_bps: float = 1.0,
    now: datetime | None = None,
) -> dict:
    """Build the spread model for one instrument and save it as JSON. Returns the model."""
    symbol = instrument.broker.get("symbol")
    if not symbol:
        raise ValueError(f"{instrument.code}: broker.symbol is not set in the instrument file")
    price = instrument.research_price
    broker_bars = load_bars(market_dir, source=BROKER_SOURCE, market=broker, symbol=symbol,
                            start=start, end=end)
    if broker_bars.empty:
        raise ValueError(f"no broker bars for {symbol}: run `qt861 market import-broker` first")
    first, last = broker_bars["open_time"].min(), broker_bars["open_time"].max()
    exchange = load_bars(market_dir, source=price.get("source", "binance"),
                         market=price.get("market", "spot"), symbol=price["symbol"],
                         interval=price.get("interval", "1m"), start=first.to_pydatetime(),
                         end=last.to_pydatetime() + pd.Timedelta(minutes=1))
    spec = latest_spec(market_dir, symbol, broker) or {}
    point = float(spec.get("point") or 0) or _guess_point(broker_bars["close"])

    b = broker_bars.set_index("open_time")
    spread_price = b["spread"].fillna(0) * point
    mid = b["close"] + spread_price / 2  # MT5 bars are built from bid prices
    model: dict = {
        "instrument": instrument.code,
        "broker_symbol": symbol,
        "created_at": (now or utc_now()).isoformat(),
        "broker_range": [first.isoformat(), last.isoformat()],
        "months_covered": round((last - first).days / 30.44, 1),
        "point": point,
        "point_source": "spec" if spec.get("point") else "guessed from prices",
        "reference": f"{price.get('source')}/{price.get('market')}/{price['symbol']}",
        "broker_bars": int(len(b)),
    }
    model["enough_history"] = model["months_covered"] >= 6
    spread_bps = spread_price / mid * 1e4
    model["spread_bps"] = _quantiles(spread_bps)
    model["spread_bps_by_hour_of_week"] = {
        int(k): float(v) for k, v in spread_bps.groupby(_hour_of_week(spread_bps.index.to_series())).median().items()
    }

    if exchange.empty:
        model["basis"] = None
        model["warning"] = "no exchange bars overlap the broker history; run `qt861 market download`"
    else:
        e = exchange.set_index("open_time")["close"]
        joined = pd.concat({"mid": mid, "exchange": e}, axis=1, join="inner").dropna()
        basis_bps = (joined["mid"] - joined["exchange"]) / joined["exchange"] * 1e4
        model["overlap_minutes"] = int(len(joined))
        model["basis_bps"] = _quantiles(basis_bps)
        model["basis_half_life_minutes"] = _half_life(basis_bps)
        ex_ret = np.log(e).diff()
        stress = ex_ret.abs() >= ex_ret.abs().quantile(0.99)
        stressed = basis_bps[basis_bps.index.isin(ex_ret[stress].index)]
        model["basis_bps_in_fast_markets"] = _quantiles(stressed.abs())
        model["spread_bps_in_fast_markets"] = _quantiles(spread_bps[spread_bps.index.isin(ex_ret[stress].index)])
        lags = lag_profile(np.log(mid).diff().dropna(), ex_ret.dropna())
        model["return_correlation_by_lag_minutes"] = {str(k): v for k, v in sorted(lags.items())}
        if lags:
            best = max(lags, key=lambda k: lags[k])
            model["best_lag_minutes"] = best
            model["time_alignment_ok"] = best in (-1, 0, 1)
        model["weekend"] = _weekend(b.index.to_series(), e)

    ticks = load_series(broker_key(symbol, "ticks", broker), market_dir, "time", start=start, end=end)
    if not ticks.empty:
        tick_mid = (ticks["bid"] + ticks["ask"]) / 2
        tick_spread = (ticks["ask"] - ticks["bid"]) / tick_mid * 1e4
        model["tick_spread_bps"] = _quantiles(tick_spread)
        model["ticks"] = int(len(ticks))
    half_spread = (model.get("tick_spread_bps") or model["spread_bps"]).get("p50", 0) / 2
    stress_half = (model.get("spread_bps_in_fast_markets") or model["spread_bps"]).get("p95", 0) / 2
    model["cost_model"] = {
        "cost_bps_per_side": round(half_spread + slippage_bps, 3),
        "stress_cost_bps_per_side": round(stress_half + 3 * slippage_bps, 3),
        "slippage_bps_assumed": slippage_bps,
        "note": "half the median spread plus slippage; stress uses the 95th percentile in fast markets",
    }
    path = model_path(market_dir, instrument.code)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    return model


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return str(value)


def _guess_point(prices: pd.Series) -> float:
    """Smallest price step seen, as a fallback when the symbol spec is missing."""
    decimals = prices.dropna().head(5000).map(lambda v: len(f"{v:.10f}".rstrip("0").split(".")[1]))
    return 10.0 ** -int(decimals.max() if len(decimals) else 2)


def _weekend(broker_times: pd.Series, exchange_close: pd.Series) -> dict:
    """Does the broker quote at weekends, and how large are the gaps around its closures."""
    weekend = broker_times.dt.day_of_week >= 5
    weekend_minutes = int(weekend.sum())
    gaps = broker_times.diff()
    closures = gaps[gaps > pd.Timedelta(minutes=30)]
    moves = []
    for end_time, gap in closures.items():
        start_time = end_time - gap
        a = exchange_close.asof(start_time) if not exchange_close.empty else np.nan
        b = exchange_close.asof(end_time) if not exchange_close.empty else np.nan
        if pd.notna(a) and pd.notna(b) and a:
            moves.append(abs(b / a - 1) * 1e4)
    return {
        "broker_quotes_on_weekends": weekend_minutes > 0,
        "weekend_minutes_quoted": weekend_minutes,
        "closures_over_30_min": int(len(closures)),
        "exchange_move_during_closure_bps": _quantiles(pd.Series(moves, dtype="float64")),
    }


def model_path(market_dir: Path, code: str) -> Path:
    return Path(market_dir) / BROKER_SOURCE / "calibration" / f"{code}.json"


def cost_model(market_dir: Path, code: str, default_bps: float = 5.0) -> dict:
    """Per-side trading cost for the backtest: the calibrated model, else a default."""
    path = model_path(market_dir, code)
    if path.is_file():
        model = json.loads(path.read_text(encoding="utf-8"))
        cost = dict(model.get("cost_model") or {})
        cost["source"] = f"calibrated {model.get('created_at', '')[:10]} from {model.get('broker_symbol')}"
        cost["enough_history"] = model.get("enough_history", False)
        return cost
    return {"cost_bps_per_side": default_bps, "stress_cost_bps_per_side": default_bps * 2,
            "source": "default (no broker calibration yet)", "enough_history": False}
