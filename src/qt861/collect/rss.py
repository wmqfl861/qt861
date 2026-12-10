"""RSS and Atom feeds: media sites, official announcements, personal newsletters."""

from __future__ import annotations

import calendar
import hashlib
from collections.abc import Callable
from datetime import datetime

import feedparser

from ..clock import UTC, utc_now
from ..config import SourceConfig
from ..store.news_db import IngestStats, Item, SourceState
from ..textnorm import canonical_url, html_to_text
from .base import FetchError, FetchResult
from .http import HttpClient

_ACCEPT = "application/rss+xml, application/atom+xml, application/xml;q=0.9, */*;q=0.8"
_MAX_KEY_LENGTH = 512


class RssCollector:
    kind = "rss"

    def __init__(
        self,
        source: SourceConfig,
        http: HttpClient,
        now_fn: Callable[[], datetime] = utc_now,
    ) -> None:
        if not source.url:
            raise ValueError(f"{source.id}: rss source without a url")
        self.source = source
        self.http = http
        self.now_fn = now_fn

    def fetch(self, state: SourceState) -> FetchResult:
        headers = {"Accept": _ACCEPT}
        if state.etag:
            headers["If-None-Match"] = state.etag
        if state.last_modified:
            headers["If-Modified-Since"] = state.last_modified
        response = self.http.get(self.source.url, headers=headers)
        received_at = self.now_fn()
        if response.status == 304:
            return FetchResult([], received_at, 304, not_modified=True, state=state)
        if response.status != 200:
            raise FetchError(f"HTTP {response.status}", http_status=response.status)
        items = parse_feed(response.content, default_lang=self.source.lang)
        new_state = SourceState(
            etag=response.headers.get("ETag"),
            last_modified=response.headers.get("Last-Modified"),
        )
        return FetchResult(items, received_at, 200, state=new_state)

    def possible_gap(
        self, result: FetchResult, stats: IngestStats, last_ok_at: datetime | None
    ) -> bool:
        # A feed lists its latest N entries. If none of them was already archived, the
        # window rolled over completely since the last fetch and entries may be lost.
        return stats.n_seen > 0 and stats.n_known == 0


def parse_feed(content: bytes, *, default_lang: str | None = None) -> list[Item]:
    """Parse feed bytes into items. Raises :class:`FetchError` if it is not a feed."""
    parsed = feedparser.parse(content)
    entries = parsed.get("entries") or []
    if not entries:
        if parsed.get("bozo") or not parsed.get("version"):
            reason = parsed.get("bozo_exception")
            detail = f": {reason}" if reason else ""
            raise FetchError(f"response is not a readable feed{detail}")
        return []
    feed_lang = _short_lang(parsed.get("feed", {}).get("language")) or default_lang
    items = []
    for entry in entries:
        item = _entry_to_item(entry, feed_lang)
        if item is not None:
            items.append(item)
    return items


def _entry_to_item(entry, lang: str | None) -> Item | None:
    url = canonical_url(entry.get("link"))
    title = html_to_text(entry.get("title"))
    summary_html = entry.get("summary") or ""
    content_html = ""
    for block in entry.get("content") or []:
        value = block.get("value") or ""
        if len(value) > len(content_html):
            content_html = value
    body_html = content_html or summary_html
    text = html_to_text(body_html)
    if not title and not text:
        return None

    # dict.get bypasses feedparser's key aliasing (which maps a missing "updated" onto
    # "published" and warns about it).
    published_at = _to_datetime(dict.get(entry, "published_parsed"))
    updated_at = _to_datetime(dict.get(entry, "updated_parsed"))
    if published_at is None:
        published_at = updated_at
    key = entry.get("id") or url
    if not key:
        stamp = published_at.isoformat() if published_at else ""
        key = "sha256:" + hashlib.sha256(f"{title}\n{stamp}".encode()).hexdigest()
    if len(key) > _MAX_KEY_LENGTH:
        key = "sha256:" + hashlib.sha256(key.encode("utf-8")).hexdigest()

    extra: dict = {}
    tags = [tag.get("term") for tag in entry.get("tags") or [] if tag.get("term")]
    if tags:
        extra["tags"] = tags
    if content_html and summary_html and content_html != summary_html:
        extra["summary"] = html_to_text(summary_html)

    return Item(
        key=key,
        title=title,
        text=text,
        url=url,
        body_html=body_html or None,
        author=entry.get("author") or None,
        lang=lang,
        published_at=published_at,
        updated_at=updated_at,
        extra=extra,
    )


def _to_datetime(parsed_time) -> datetime | None:
    """feedparser gives UTC ``struct_time``; anything unusable becomes None."""
    if not parsed_time:
        return None
    try:
        return datetime.fromtimestamp(calendar.timegm(parsed_time), UTC)
    except (OverflowError, ValueError, TypeError, OSError):
        return None


def _short_lang(value: str | None) -> str | None:
    if not value:
        return None
    return value.strip().lower().split("-")[0] or None
