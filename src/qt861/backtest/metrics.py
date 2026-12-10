"""Evaluation statistics (plan, "检验指标").

* rank IC: Spearman correlation of a score with the later return; its t-statistic uses
  Newey-West standard errors, because returns over a horizon longer than the decision
  step overlap and are not independent;
* stability: the IC month by month;
* event study: the average price path after large moves of the signal, and before them
  (a signal that only follows price shows its move in the "before" columns);
* hit rate by market regime (trend, range, high volatility);
* the increment over the price baselines: does the score still explain returns once
  momentum and funding are in the regression (rank regression, Newey-West t);
* a simple strategy that holds ``score`` as its position between decisions, with costs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import timedelta

import numpy as np
import pandas as pd

MIN_OBS = 20


def ranks(values) -> np.ndarray:
    """Ranks scaled to zero mean and unit variance (ties share their average rank)."""
    series = pd.Series(values, dtype="float64").rank(method="average")
    std = series.std(ddof=0)
    return ((series - series.mean()) / std).to_numpy() if std and std > 0 else np.zeros(len(series))


def lags_for(horizon: timedelta, step: timedelta) -> int:
    """Newey-West lags: how many later observations overlap one return."""
    if step.total_seconds() <= 0:
        return 1
    return max(1, math.ceil(horizon / step) - 1) if horizon > step else 1


def newey_west(y: np.ndarray, x: np.ndarray, lags: int) -> dict:
    """OLS with an intercept and Newey-West (Bartlett) standard errors."""
    y = np.asarray(y, dtype="float64")
    x = np.asarray(x, dtype="float64")
    if x.ndim == 1:
        x = x[:, None]
    n = len(y)
    design = np.column_stack([np.ones(n), x])
    k = design.shape[1]
    if n <= k + 1:
        return {"n": n, "beta": [math.nan] * k, "se": [math.nan] * k, "t": [math.nan] * k, "r2": math.nan}
    xtx_inv = np.linalg.pinv(design.T @ design)
    beta = xtx_inv @ design.T @ y
    resid = y - design @ beta
    scores = design * resid[:, None]
    meat = scores.T @ scores
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1 - lag / (lags + 1)
        cross = scores[lag:].T @ scores[:-lag]
        meat += weight * (cross + cross.T)
    cov = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, beta / se, np.nan)
    total = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (resid ** 2).sum() / total if total > 0 else math.nan
    return {"n": n, "beta": beta.tolist(), "se": se.tolist(), "t": t.tolist(), "r2": float(r2)}


def _constant(values: np.ndarray) -> bool:
    """No variation at all (a float std of a constant series need not be exactly 0)."""
    return len(values) == 0 or bool(np.nanmax(values) == np.nanmin(values))


def _finite(*columns) -> np.ndarray:
    mask = np.ones(len(columns[0]), dtype=bool)
    for column in columns:
        mask &= np.isfinite(np.asarray(column, dtype="float64"))
    return mask


def rank_ic(score, ret, lags: int) -> dict:
    score = np.asarray(score, dtype="float64")
    ret = np.asarray(ret, dtype="float64")
    mask = _finite(score, ret)
    n = int(mask.sum())
    if n < MIN_OBS or _constant(score[mask]):
        return {"ic": None, "t": None, "n": n}
    rs, rr = ranks(score[mask]), ranks(ret[mask])
    fit = newey_west(rr, rs, lags)
    ic = float(np.corrcoef(rs, rr)[0, 1])
    return {"ic": round(ic, 4), "t": _round(fit["t"][1], 2), "n": n}


def _round(value, digits: int = 4):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return round(float(value), digits)


def ic_by_month(times: pd.Series, score, ret) -> pd.DataFrame:
    frame = pd.DataFrame({"t": pd.to_datetime(times, utc=True), "s": score, "r": ret}).dropna()
    rows = []
    for period, part in frame.groupby(frame["t"].dt.strftime("%Y-%m")):
        if len(part) < 5 or part["s"].nunique() < 2:
            continue
        rows.append({"month": period, "ic": float(np.corrcoef(ranks(part["s"]), ranks(part["r"]))[0, 1]),
                     "n": len(part)})
    return pd.DataFrame(rows, columns=["month", "ic", "n"])


def ic_stability(monthly: pd.DataFrame) -> dict:
    if monthly.empty:
        return {"months": 0}
    values = monthly["ic"].to_numpy()
    mean, std = float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else math.nan
    return {
        "months": len(values),
        "mean": _round(mean),
        "std": _round(std),
        "ir": _round(mean / std, 2) if std and std > 0 else None,
        "share_positive": _round(float((values > 0).mean()), 3),
        "t": _round(mean / std * math.sqrt(len(values)), 2) if std and std > 0 else None,
        "worst": _round(float(values.min())),
        "best": _round(float(values.max())),
    }


def event_study(times: Sequence, score, paths: pd.DataFrame, *, threshold: float = 0.3,
                min_events: int = 10) -> dict:
    """Average signed return path after the signal moved by at least ``threshold``.

    ``paths`` holds one column per offset (as made by ``PriceHistory.path_returns``),
    one row per decision, in the same order as ``score``. With fewer than ``min_events``
    such moves, the largest tenth of all moves is used instead.
    """
    score = np.asarray(score, dtype="float64")
    change = np.diff(score, prepend=np.nan)
    size = np.abs(change)
    rule = f"变化幅度 ≥ {threshold}"
    chosen = np.isfinite(size) & (size >= threshold)
    if chosen.sum() < min_events:
        finite = size[np.isfinite(size) & (size > 0)]
        if len(finite) >= min_events:
            cut = float(np.quantile(finite, 0.9))
            chosen = np.isfinite(size) & (size >= cut) & (size > 0)
            rule = f"变化幅度最大的 10%（≥ {cut:.2f}）"
    sign = np.sign(change)
    out: dict = {"rule": rule, "events": int(chosen.sum()), "path": {}}
    if chosen.sum() == 0:
        return out
    for column in paths.columns:
        values = paths[column].to_numpy(dtype="float64")[chosen] * sign[chosen]
        values = values[np.isfinite(values)]
        if len(values) == 0:
            continue
        std = values.std(ddof=1) if len(values) > 1 else math.nan
        out["path"][column] = {
            "mean_bps": _round(values.mean(), 1),
            "t": _round(values.mean() / std * math.sqrt(len(values)), 2) if std and std > 0 else None,
            "n": len(values),
        }
    return out


def hit_rates(score, ret, regime, *, neutral: float = 0.1) -> list[dict]:
    """Share of non-neutral signals whose sign matched the return, by market regime."""
    frame = pd.DataFrame({"s": np.asarray(score, dtype="float64"), "r": np.asarray(ret, dtype="float64"),
                          "g": list(regime)})
    frame = frame[np.isfinite(frame["s"]) & np.isfinite(frame["r"]) & (frame["s"].abs() >= neutral)]
    rows = []
    groups = [("all", frame)] + [(name, frame[frame["g"] == name]) for name in ("trend", "range", "high_vol")]
    for name, part in groups:
        if part.empty:
            rows.append({"regime": name, "n": 0, "hit_rate": None, "mean_signed_bps": None})
            continue
        signed = np.sign(part["s"]) * part["r"]
        rows.append({"regime": name, "n": len(part), "hit_rate": _round(float((signed > 0).mean()), 3),
                     "mean_signed_bps": _round(float(signed.mean()), 1)})
    return rows


def incremental(ret, score, baselines: pd.DataFrame, lags: int) -> dict:
    """Rank regression of the return on the baselines, then on baselines plus the score."""
    ret = np.asarray(ret, dtype="float64")
    score = np.asarray(score, dtype="float64")
    base_mask = _finite(ret, score)
    # A baseline joins only if it covers most decisions (funding history can be shorter).
    need = max(MIN_OBS, 0.8 * base_mask.sum())
    usable = [c for c in baselines.columns
              if np.isfinite(baselines[c].to_numpy(dtype="float64")[base_mask]).sum() >= need]
    columns = [baselines[c].to_numpy(dtype="float64") for c in usable]
    mask = _finite(ret, score, *columns) if columns else _finite(ret, score)
    n = int(mask.sum())
    if n < MIN_OBS or _constant(score[mask]):
        return {"n": n, "baselines": usable}
    y = ranks(ret[mask])
    base = np.column_stack([ranks(c[mask]) for c in columns]) if columns else np.zeros((n, 0))
    full = np.column_stack([base, ranks(score[mask])]) if columns else ranks(score[mask])[:, None]
    fit_full = newey_west(y, full, lags)
    fit_base = newey_west(y, base, lags) if columns else {"r2": 0.0, "t": []}
    return {
        "n": n,
        "baselines": usable,
        "r2_baselines": _round(fit_base["r2"], 4),
        "r2_with_score": _round(fit_full["r2"], 4),
        "delta_r2": _round(fit_full["r2"] - (fit_base["r2"] or 0.0), 4),
        "coef_score": _round(fit_full["beta"][-1], 4),
        "t_score": _round(fit_full["t"][-1], 2),
        "t_baselines": {name: _round(fit_full["t"][i + 1], 2) for i, name in enumerate(usable)},
    }


MIN_NONOVERLAP = 10


def nonoverlapping(ret, score, baselines: pd.DataFrame, every: int) -> dict:
    """The incremental regression on every ``every``-th decision only, so that no two
    returns overlap: a check that the Newey-West correction is not flattering the t value
    (with a 4-hour step a 1-week return overlaps the next 41)."""
    every = max(1, int(every))
    ret = np.asarray(ret, dtype="float64")
    score = np.asarray(score, dtype="float64")
    base_mask = _finite(ret, score)
    need = max(MIN_NONOVERLAP, 0.8 * base_mask.sum())
    usable = [c for c in baselines.columns
              if np.isfinite(baselines[c].to_numpy(dtype="float64")[base_mask]).sum() >= need]
    picks = np.flatnonzero(base_mask)[::every]
    columns = [baselines[c].to_numpy(dtype="float64")[picks] for c in usable]
    y_raw, x_raw = ret[picks], score[picks]
    mask = _finite(y_raw, x_raw, *columns) if columns else _finite(y_raw, x_raw)
    n = int(mask.sum())
    if n < MIN_NONOVERLAP or _constant(x_raw[mask]):
        return {"n": n, "every": every}
    y = ranks(y_raw[mask])
    x = np.column_stack([*(ranks(c[mask]) for c in columns), ranks(x_raw[mask])])
    fit = newey_west(y, x, 0)
    return {"n": n, "every": every, "coef_score": _round(fit["beta"][-1], 4), "t_score": _round(fit["t"][-1], 2)}


def strategy(times: Sequence, positions, entry_prices, *, cost_bps: float) -> dict:
    """Hold ``position`` (clipped to [-1, 1]) from each entry to the next one.

    Costs are paid on every change of position: ``|change| * cost_bps`` per side.
    """
    position = np.clip(np.nan_to_num(np.asarray(positions, dtype="float64")), -1, 1)
    prices = np.asarray(entry_prices, dtype="float64")
    times = pd.to_datetime(pd.Series(times), utc=True)
    if len(prices) < 3:
        return {"periods": 0}
    with np.errstate(divide="ignore", invalid="ignore"):
        period = prices[1:] / prices[:-1] - 1
    held = position[:-1]
    valid = np.isfinite(period)
    gross = np.where(valid, held * period, 0.0)
    turnover = np.abs(np.diff(np.concatenate([[0.0], held])))
    net = gross - turnover * cost_bps / 1e4
    step = times.diff().dropna().dt.total_seconds().median()
    per_year = 365 * 86400 / step if step and step > 0 else math.nan

    def stats(values: np.ndarray) -> dict:
        equity = np.cumprod(1 + values)
        drawdown = equity / np.maximum.accumulate(equity) - 1
        mean, std = values.mean(), values.std(ddof=1)
        return {
            "total_return_pct": _round((equity[-1] - 1) * 100, 2),
            "annual_return_pct": _round(mean * per_year * 100, 2),
            "annual_vol_pct": _round(std * math.sqrt(per_year) * 100, 2),
            "sharpe": _round(mean / std * math.sqrt(per_year), 2) if std > 0 else None,
            "max_drawdown_pct": _round(drawdown.min() * 100, 2),
        }

    return {
        "periods": int(valid.sum()),
        "periods_per_year": _round(per_year, 1),
        "cost_bps_per_side": cost_bps,
        "turnover_per_year": _round(turnover.sum() / max(len(turnover), 1) * per_year, 1),
        "gross": stats(gross),
        "net": stats(net),
        "hit_rate": _round(float((gross[valid & (held != 0)] > 0).mean()), 3) if (valid & (held != 0)).any() else None,
    }
