"""CFTC Commitments of Traders: weekly futures positioning by trader category.

Positions are as of Tuesday and published on Friday at 15:30 New York time. A backtest
must align each report with its *release*, not its as-of date. The time a report counts
as visible (``release_at``) is never earlier than its real release:

* Holiday weeks publish later than the Friday rule, so :data:`RELEASE_SAFETY` adds a
  margin (3 days and 1 hour) that covers them, at the cost of using regular reports a
  few days late.
* Releases the CFTC moved further than that, such as the backlog after the 2025 lapse
  in appropriations, are listed in :data:`DELAYED_RELEASES` with their real date.
* A report that first appeared in a download made after the first one counts from that
  download (``first_seen_at``), whatever the rule says. That covers delays nobody
  announced in advance, and it is exact for the live record. It also fits the twice-a-week
  schedule the CFTC announced for the end of 2026 (Monday data on Wednesday, Wednesday
  data on Friday), for which the Friday rule is only late, never early.

Data comes from the CFTC public reporting API (Socrata). The default dataset is the
Traders in Financial Futures, futures-only report; set ``dataset`` to use another one.
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from ..clock import UTC
from ..collect.base import FetchError
from ..collect.http import HttpClient

SOCRATA_BASE = "https://publicreporting.cftc.gov/resource"
#: Traders in Financial Futures, futures only (unverified id; set in settings.yaml).
DEFAULT_DATASET = "gpe5-46if"
NEW_YORK = ZoneInfo("America/New_York")
#: Extra delay on top of the Friday 15:30 rule, covering holiday-week releases.
RELEASE_SAFETY = timedelta(days=3, hours=1)

#: Reports published later than the rule plus :data:`RELEASE_SAFETY`: report date ->
#: publication day in New York. Source: CFTC, "COT Historical Special Announcements"
#: (the accelerated backlog schedule of 2025-12-09 after the lapse in appropriations of
#: 2025-10-01 to 11-12, and the holiday update of 2025-12-19). The time of day was not
#: announced, so each counts as visible from 00:00 New York the day after.
DELAYED_RELEASES: dict[date, date] = {
    date(2025, 1, 7): date(2025, 1, 13),  # offices closed 2025-01-09 (national day of mourning)
    date(2025, 9, 30): date(2025, 11, 19),
    date(2025, 10, 7): date(2025, 11, 21),
    date(2025, 10, 14): date(2025, 11, 25),
    date(2025, 10, 21): date(2025, 12, 2),
    date(2025, 10, 28): date(2025, 12, 5),
    date(2025, 11, 4): date(2025, 12, 9),
    date(2025, 11, 10): date(2025, 12, 10),
    date(2025, 11, 18): date(2025, 12, 12),
    date(2025, 11, 25): date(2025, 12, 15),
    date(2025, 12, 2): date(2025, 12, 17),
    date(2025, 12, 9): date(2025, 12, 19),
    date(2025, 12, 16): date(2025, 12, 23),
    date(2025, 12, 23): date(2025, 12, 31),  # offices closed 2025-12-24 and 12-26
}

#: Columns that stay text even when their values look numeric (codes, names, dates).
TEXT_MARKERS = ("name", "code", "date", "units", "futonly", "id")


def release_time(report_date: date, *, safe: bool = True) -> datetime:
    """Release by the rule: the Friday after the Tuesday ``report_date``, 15:30 New York
    (plus :data:`RELEASE_SAFETY` when ``safe``), or the known late release."""
    delayed = DELAYED_RELEASES.get(report_date)
    if delayed is not None:
        return datetime.combine(delayed + timedelta(days=1), time(0, 0), NEW_YORK).astimezone(UTC)
    delta = (4 - report_date.weekday()) % 7 or 7
    friday = report_date + timedelta(days=delta)
    local = datetime.combine(friday, time(15, 30), NEW_YORK)
    released = local.astimezone(UTC)
    return released + RELEASE_SAFETY if safe else released


def fetch_reports(
    http: HttpClient,
    name_like: str,
    *,
    dataset: str = DEFAULT_DATASET,
    since: date | None = None,
    app_token: str | None = None,
    page_size: int = 50000,
) -> pd.DataFrame:
    """All rows whose market name contains ``name_like`` (case-insensitive)."""
    where = f"upper(market_and_exchange_names) like '%{name_like.upper()}%'"
    if since is not None:
        where += f" AND report_date_as_yyyy_mm_dd >= '{since.isoformat()}T00:00:00'"
    headers = {}
    token = app_token or os.environ.get("CFTC_APP_TOKEN")
    if token:
        headers["X-App-Token"] = token
    frames = []
    offset = 0
    while True:
        params = {
            "$where": where,
            "$order": "report_date_as_yyyy_mm_dd",
            "$limit": str(page_size),
            "$offset": str(offset),
        }
        response = http.get(f"{SOCRATA_BASE}/{dataset}.json", params=params, headers=headers)
        if response.status != 200:
            raise FetchError(f"CFTC HTTP {response.status}", http_status=response.status)
        rows = json.loads(response.content)
        if not isinstance(rows, list):
            raise FetchError("unexpected CFTC response")
        frames.append(parse_rows(rows))
        if len(rows) < page_size:
            break
        offset += page_size
    return pd.concat(frames, ignore_index=True) if frames else parse_rows([])


def parse_rows(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=["report_date", "release_at", "market_and_exchange_names"])
    frame["report_date"] = pd.to_datetime(frame["report_date_as_yyyy_mm_dd"]).dt.date
    for column in list(frame.columns):
        if column == "report_date" or any(marker in column for marker in TEXT_MARKERS):
            continue
        converted = pd.to_numeric(frame[column], errors="coerce")
        # Convert only when every present value is a number.
        if converted.notna().sum() == frame[column].notna().sum():
            frame[column] = converted
    frame["release_at"] = frame["report_date"].map(release_time)
    return frame.sort_values(["report_date", "market_and_exchange_names"]).reset_index(drop=True)


def reports_path(macro_dir: Path, name: str) -> Path:
    return Path(macro_dir) / "cftc" / f"{name}.parquet"


def _release_times(frame: pd.DataFrame) -> pd.Series:
    """``first_seen_at`` where known, else the rule (with the known late releases)."""
    rule = pd.to_datetime(frame["report_date"].map(release_time), utc=True)
    if "first_seen_at" not in frame:
        return rule
    seen = pd.to_datetime(frame["first_seen_at"], utc=True)
    return seen.where(seen.notna(), rule)


def merge_reports(old: pd.DataFrame | None, new: pd.DataFrame, seen_at: datetime) -> pd.DataFrame:
    """A fresh download combined with the stored reports.

    Reports dated after every stored one were published since the last download: they
    are visible from ``seen_at``. Rows of dates already stored (a market renamed, a
    correction) keep their stored first sighting, or the rule. Nothing from the first
    download has a sighting: that is history, timed by the rule.
    """
    new = new.copy()
    keys = ["report_date", "market_and_exchange_names"]
    first: list = [None] * len(new)
    if old is not None and not old.empty:
        sightings = (pd.to_datetime(old["first_seen_at"], utc=True) if "first_seen_at" in old
                     else pd.Series(pd.NaT, index=old.index))
        known = {key: when for key, when in zip(old[keys].itertuples(index=False, name=None), sightings, strict=True)
                 if pd.notna(when)}
        last_stored = max(old["report_date"])
        first = [known.get(key, seen_at if key[0] > last_stored else None)
                 for key in new[keys].itertuples(index=False, name=None)]
        # Keep stored rows the download no longer has.
        fetched = set(new[keys].itertuples(index=False, name=None))
        gone = old[[key not in fetched for key in old[keys].itertuples(index=False, name=None)]]
        if not gone.empty:
            first += list(sightings[gone.index])
            new = pd.concat([new, gone.drop(columns=["first_seen_at"], errors="ignore")], ignore_index=True)
    new["first_seen_at"] = pd.to_datetime(pd.Series(first, index=new.index, dtype=object), utc=True)
    new["release_at"] = _release_times(new)
    return new.sort_values(["report_date", "market_and_exchange_names"]).reset_index(drop=True)


def save_reports(macro_dir: Path, name: str, frame: pd.DataFrame, seen_at: datetime) -> Path:
    """Store a download, keeping when each report was first seen (see :func:`merge_reports`)."""
    path = reports_path(macro_dir, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    merged = merge_reports(load_reports(macro_dir, name), frame, seen_at)
    tmp = path.with_suffix(".parquet.tmp")
    merged.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def load_reports(macro_dir: Path, name: str) -> pd.DataFrame | None:
    path = reports_path(macro_dir, name)
    if not path.is_file():
        return None
    frame = pd.read_parquet(path)
    frame["report_date"] = pd.to_datetime(frame["report_date"]).dt.date
    # Timed again on every load, so a file written under older rules gets the current ones.
    frame["release_at"] = _release_times(frame)
    return frame


def reports_as_of(frame: pd.DataFrame, as_of: datetime, market: str | None = None) -> pd.DataFrame:
    """Reports already released at ``as_of`` (optionally one market only)."""
    released = pd.to_datetime(frame["release_at"], utc=True) <= pd.Timestamp(as_of)
    out = frame[released]
    if market:
        out = out[out["market_and_exchange_names"].str.upper() == market.upper()]
    return out
