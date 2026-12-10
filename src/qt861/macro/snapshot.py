"""Macro context as it was knowable at a decision time: FRED vintages, calendar, CFTC."""

from __future__ import annotations

import math
import numbers
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .calendar import load_calendar, recent_releases, upcoming_events
from .cftc import load_reports, reports_as_of
from .fred import load_series

#: Plain-language names the model sees for the default FRED series.
FRED_LABELS = {
    "DFF": "Fed funds effective rate (%)",
    "DGS10": "US 10-year Treasury yield (%)",
    "DFII10": "US 10-year real yield (%)",
    "T10YIE": "10-year breakeven inflation (%)",
    "DTWEXBGS": "Broad trade-weighted US dollar index",
    "WALCL": "Fed balance sheet total assets ($m)",
    "RRPONTSYD": "Overnight reverse repo ($bn)",
    "CPIAUCSL": "CPI index",
    "PAYEMS": "Nonfarm payrolls (thousands)",
    "UNRATE": "Unemployment rate (%)",
    "M2SL": "M2 money stock ($bn)",
}


def _clean(value):
    if value is None:
        return None
    if isinstance(value, np.generic):  # numpy numbers -> plain Python ones for JSON
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _is_number(value) -> bool:
    """Plain or numpy numbers (CFTC position counts are numpy integers), not booleans."""
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


class MacroView:
    """Loads the macro files once; ``snapshot(as_of)`` slices them for one decision."""

    def __init__(self, macro_dir: Path, instrument) -> None:
        self.instrument = instrument
        self.fred = {}
        for series_id in instrument.fred_series:
            series = load_series(macro_dir, series_id)
            if series is not None and not series.frame.empty:
                self.fred[series_id] = series
        self.calendar = load_calendar(macro_dir)
        self.cftc = load_reports(macro_dir, instrument.code)

    def snapshot(self, as_of: datetime) -> dict:
        out: dict = {}
        fred = {}
        for series_id, series in self.fred.items():
            history = series.history_as_of(as_of).dropna()
            if history.empty:
                continue
            last_date, last = history.index[-1], float(history.iloc[-1])
            month_ago = history[: last_date - pd.Timedelta(days=28)]
            fred[series_id] = {
                "label": FRED_LABELS.get(series_id, series_id),
                "value": round(last, 4),
                "observation_date": last_date.date().isoformat(),
                "change_vs_month_earlier": round(last - float(month_ago.iloc[-1]), 4) if len(month_ago) else None,
            }
        if fred:
            out["fred"] = fred
        cal = self.instrument.calendar
        currencies = tuple(cal.get("currencies") or ())
        importance = float(cal.get("min_importance", 2))
        upcoming = upcoming_events(self.calendar, as_of, hours=72, currencies=currencies,
                                   min_importance=importance)
        if not upcoming.empty:
            out["calendar_next_72h"] = [
                {"time_utc": row.time_utc, "event": row.event_name, "currency": row.currency,
                 "importance": _clean(row.importance), "forecast": _clean(row.forecast),
                 "previous": _clean(row.previous)}
                for row in upcoming.head(25).itertuples()
            ]
        released = recent_releases(self.calendar, as_of, hours=48, currencies=currencies,
                                   min_importance=importance)
        if not released.empty:
            out["calendar_last_48h"] = [
                {"time_utc": row.time_utc, "event": row.event_name, "actual": _clean(row.actual),
                 "forecast": _clean(row.forecast), "surprise": _clean(row.surprise)}
                for row in released.tail(25).itertuples()
            ]
        if self.cftc is not None and not self.cftc.empty:
            market = self.instrument.cftc.get("primary_market")
            reports = reports_as_of(self.cftc, as_of, market)
            if not reports.empty:
                latest = reports.sort_values(["report_date", "release_at"]).iloc[-1]
                keep = {k: _clean(v) for k, v in latest.items() if _is_number(v)}
                out["cftc_latest"] = {
                    "report_date": str(latest.get("report_date_as_yyyy_mm_dd", ""))[:10],
                    "released_at": latest["release_at"].isoformat(),
                    **{k: v for k, v in list(keep.items())[:20]},
                }
        return out

    def scheduled_risk(self, as_of: datetime, hours: float = 72) -> list[dict]:
        cal = self.instrument.calendar
        upcoming = upcoming_events(self.calendar, as_of, hours=hours,
                                   currencies=tuple(cal.get("currencies") or ()),
                                   min_importance=float(cal.get("min_importance", 2)))
        return [{"time_utc": r.time_utc, "event": r.event_name, "importance": _clean(r.importance)}
                for r in upcoming.itertuples()]


__all__ = ["FRED_LABELS", "MacroView"]
