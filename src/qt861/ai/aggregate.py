"""Code-only measures: the bottom-up signal and news attention.

The plan compares two ways of quantifying: bottom-up, where code adds up the item scores
with source weights and a decay half-life (tunable and auditable), and top-down, where the
model judges from the whole state. This module is the bottom-up side; it never calls a
model. It also computes ``attention_z``, the news volume against its recent norm.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from datetime import datetime, timedelta

from ..clock import from_iso
from .cluster import Event

#: How much an item with a given impact horizon counts for each signal horizon.
HORIZON_WEIGHTS = {
    "1d": {"intraday": 1.0, "days": 0.8, "weeks": 0.3, "months": 0.1},
    "1w": {"intraday": 0.2, "days": 0.8, "weeks": 1.0, "months": 0.4},
    "1m": {"intraday": 0.0, "days": 0.3, "weeks": 0.8, "months": 1.0},
}
DEFAULT_HALF_LIVES = {"intraday": 6.0, "days": 48.0, "weeks": 240.0, "months": 720.0}
LOOKBACK = timedelta(days=60)
VERSION = "bottom-up-v1"


def bottom_up(events: Sequence[Event], as_of: datetime, *, half_lives: dict | None = None,
              source_weights: dict | None = None, scale: float = 1.5) -> dict:
    """Score and conviction per horizon from the events visible at ``as_of``."""
    half_lives = {**DEFAULT_HALF_LIVES, **(half_lives or {})}
    total = {h: 0.0 for h in HORIZON_WEIGHTS}
    gross = {h: 0.0 for h in HORIZON_WEIGHTS}
    used = 0
    for event in events:
        s = event.summary(source_weights)
        age_hours = max((as_of - from_iso(s["first_available_at"])).total_seconds() / 3600, 0.0)
        decay = 0.5 ** (age_hours / float(half_lives.get(s["horizon"], 48.0)))
        if decay < 0.01:
            continue
        attention = 1.0 + math.log(max(s["n_sources"], 1))
        value = s["direction"] * s["strength"] * s["credibility"] * attention * decay * (0.5 + 0.5 * s["novelty"])
        if value == 0:
            continue
        used += 1
        for horizon, weights in HORIZON_WEIGHTS.items():
            weight = weights.get(s["horizon"], 0.5)
            total[horizon] += value * weight
            gross[horizon] += abs(value) * weight
    out: dict = {"events_used": used, "version": VERSION, "scale": scale}
    for horizon in HORIZON_WEIGHTS:
        score = math.tanh(total[horizon] / scale)
        agreement = abs(total[horizon]) / gross[horizon] if gross[horizon] else 0.0
        amount = 1 - math.exp(-gross[horizon] / scale)
        out[horizon] = {"score": round(score, 4), "conviction": round(agreement * amount, 4),
                        "net": round(total[horizon], 4), "gross": round(gross[horizon], 4)}
    return out


def attention_z(events: Sequence[Event], as_of: datetime, *, days: int = 30, min_days: int = 7,
                history_start: datetime | None = None) -> float | None:
    """News items in the last 24 hours against the daily counts of the previous ``days``.

    Counts reports (event members), each at the time it became visible. Returns None until
    ``min_days`` of history exist. Adding sources raises counts too; the z-score adapts
    after a month.
    """
    times = sorted(from_iso(m.at) for e in events for m in e.current() if from_iso(m.at) <= as_of)
    if not times:
        return None
    start = history_start or times[0]
    if as_of - start < timedelta(days=min_days + 1):
        return None
    last = sum(1 for t in times if t > as_of - timedelta(days=1))
    counts = []
    for d in range(1, days + 1):
        hi = as_of - timedelta(days=d)
        lo = hi - timedelta(days=1)
        if lo < start:
            break
        counts.append(sum(1 for t in times if lo < t <= hi))
    if len(counts) < min_days:
        return None
    mean = statistics.fmean(counts)
    std = max(statistics.pstdev(counts), 1.0, math.sqrt(mean) if mean > 0 else 1.0)
    return round((last - mean) / std, 3)
