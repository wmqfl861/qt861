"""GDELT DOC 2.0: a worldwide news index, used for breadth and for coverage volume.

GDELT returns headlines and links, not article bodies. Its ``seendate`` is the time its
crawler saw the article, which is stored as ``published_at``: the article was public no
later than that.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timedelta

from ..clock import UTC, utc_now
from ..config import SourceConfig
from ..store.news_db import IngestStats, Item, SourceState
from ..textnorm import canonical_url, normalize_ws
from .base import FetchError, FetchResult
from .http import HttpClient

GDELT_DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

_LANG_CODES = {
    "english": "en", "chinese": "zh", "japanese": "ja", "korean": "ko", "spanish": "es",
    "german": "de", "french": "fr", "russian": "ru", "portuguese": "pt", "italian": "it",
    "turkish": "tr", "arabic": "ar", "vietnamese": "vi", "indonesian": "id",
}
_EXTRA_FIELDS = ("domain", "language", "sourcecountry", "socialimage", "url_mobile")


class GdeltCollector:
    kind = "gdelt"

    def __init__(
        self,
        source: SourceConfig,
        http: HttpClient,
        now_fn: Callable[[], datetime] = utc_now,
    ) -> None:
        if not source.query or not source.timespan_minutes:
            raise ValueError(f"{source.id}: gdelt source needs query and timespan_minutes")
        self.source = source
        self.http = http
        self.now_fn = now_fn

    def fetch(self, state: SourceState) -> FetchResult:
        params = {
            "query": self.source.query,
            "mode": "ArtList",
            "format": "json",
            "maxrecords": str(self.source.max_records),
            "sort": "DateDesc",
            "timespan": f"{self.source.timespan_minutes}min",
        }
        response = self.http.get(GDELT_DOC_URL, params=params)
        received_at = self.now_fn()
        if response.status != 200:
            raise FetchError(f"HTTP {response.status}", http_status=response.status)
        items, raw_count = parse_artlist_counted(response.content, default_lang=self.source.lang)
        # A full page is judged on the rows GDELT returned, before duplicates and rows
        # without a title or link are dropped: those still took a place on the page.
        return FetchResult(
            items, received_at, 200, truncated=raw_count >= self.source.max_records
        )

    def possible_gap(
        self, result: FetchResult, stats: IngestStats, last_ok_at: datetime | None
    ) -> bool:
        # Two ways to lose articles: the page was full, or the previous good fetch is
        # older than the rolling window this fetch covers.
        if result.truncated:
            return True
        if last_ok_at is None:
            return False
        window = timedelta(minutes=self.source.timespan_minutes or 0)
        return result.received_at - last_ok_at > window


def parse_artlist(content: bytes, *, default_lang: str | None = None) -> list[Item]:
    """Parse an ArtList JSON response. GDELT reports errors as plain text, not JSON."""
    return parse_artlist_counted(content, default_lang=default_lang)[0]


def parse_artlist_counted(content: bytes, *, default_lang: str | None = None) -> tuple[list[Item], int]:
    """Items, and the number of article rows GDELT returned before any were dropped."""
    text = content.decode("utf-8", errors="replace").strip()
    if not text:
        return [], 0
    try:
        data = json.loads(text)
    except ValueError:
        raise FetchError(f"GDELT did not return JSON: {text[:200]!r}") from None
    if not isinstance(data, dict):
        raise FetchError(f"unexpected GDELT response of type {type(data).__name__}")

    items: list[Item] = []
    seen_keys: set[str] = set()
    articles = data.get("articles") or []
    for article in articles:
        if not isinstance(article, dict):
            continue
        url = canonical_url(article.get("url"))
        title = normalize_ws(article.get("title"))
        if not url or not title or url in seen_keys:
            continue
        seen_keys.add(url)
        extra = {name: article[name] for name in _EXTRA_FIELDS if article.get(name)}
        extra["published_at_source"] = "gdelt_seendate"
        language = (article.get("language") or "").strip().lower()
        items.append(
            Item(
                key=url,
                title=title,
                url=url,
                lang=_LANG_CODES.get(language) or language or default_lang,
                published_at=_parse_seendate(article.get("seendate")),
                extra=extra,
            )
        )
    return items, len(articles) if isinstance(articles, list) else 0


def _parse_seendate(value) -> datetime | None:
    """``20261209T151500Z`` -> aware UTC datetime."""
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value.strip(), "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    except ValueError:
        return None


# ------------------------------------------------------------------- backfill


def _gdelt_stamp(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y%m%d%H%M%S")


def backfill_gdelt(
    store,
    http: HttpClient,
    source: SourceConfig,
    start: datetime,
    end: datetime,
    *,
    window: timedelta = timedelta(hours=6),
    min_window: timedelta = timedelta(minutes=15),
    pause_seconds: float = 5.0,
    sleep_fn: Callable[[float], None] | None = None,
    now_fn: Callable[[], datetime] = utc_now,
) -> tuple[int, int]:
    """Fetch ``[start, end)`` window by window and store it as ``backfill`` items.

    A window that comes back full (``max_records`` rows) may have lost articles, so it is
    split in half until it fits or reaches ``min_window``. Returns ``(requests, new)``.
    GDELT asks clients to keep to about one request every five seconds.
    """
    import time as _time

    sleep = sleep_fn or _time.sleep
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start and end must be timezone-aware")
    pending = []
    cursor = start
    while cursor < end:
        pending.append((cursor, min(cursor + window, end)))
        cursor += window
    requests_made = new = 0
    while pending:
        lo, hi = pending.pop(0)
        if requests_made:
            sleep(pause_seconds)
        params = {
            "query": source.query,
            "mode": "ArtList",
            "format": "json",
            "maxrecords": str(source.max_records),
            "sort": "DateAsc",
            "startdatetime": _gdelt_stamp(lo),
            "enddatetime": _gdelt_stamp(hi),
        }
        response = http.get(GDELT_DOC_URL, params=params)
        requests_made += 1
        if response.status != 200:
            raise FetchError(f"HTTP {response.status}", http_status=response.status)
        items, raw_count = parse_artlist_counted(response.content, default_lang=source.lang)
        if raw_count >= source.max_records and hi - lo > min_window:
            middle = lo + (hi - lo) / 2
            pending[:0] = [(lo, middle), (middle, hi)]
            continue
        stats = store.record_items(source.id, items, seen_at=now_fn(), ingest_mode="backfill")
        new += stats.n_new
    return requests_made, new


def parse_timeline(content: bytes) -> list[tuple[datetime, float, float | None]]:
    """Parse a ``TimelineVolRaw`` JSON response into ``(time, count, norm)`` rows.

    The response is ``{"timeline": [{"series": ..., "data": [{"date": "20261201T000000Z",
    "value": 12, "norm": 3456}, ...]}]}``. Unknown shapes raise :class:`FetchError`.
    """
    text = content.decode("utf-8", errors="replace").strip()
    try:
        data = json.loads(text)
    except ValueError:
        raise FetchError(f"GDELT did not return JSON: {text[:200]!r}") from None
    series = (data or {}).get("timeline") if isinstance(data, dict) else None
    if not series:
        return []
    rows = []
    for point in series[0].get("data") or []:
        when = _parse_seendate(point.get("date"))
        if when is None:
            continue
        try:
            value = float(point.get("value"))
        except (TypeError, ValueError):
            continue
        norm = point.get("norm")
        rows.append((when, value, float(norm) if norm is not None else None))
    return rows


def fetch_timeline(
    http: HttpClient, query: str, start: datetime, end: datetime
) -> list[tuple[datetime, float, float | None]]:
    """Coverage volume (distinct matching articles per step) for ``[start, end)``."""
    params = {
        "query": query,
        "mode": "TimelineVolRaw",
        "format": "json",
        "startdatetime": _gdelt_stamp(start),
        "enddatetime": _gdelt_stamp(end),
    }
    response = http.get(GDELT_DOC_URL, params=params)
    if response.status != 200:
        raise FetchError(f"HTTP {response.status}", http_status=response.status)
    return parse_timeline(response.content)
