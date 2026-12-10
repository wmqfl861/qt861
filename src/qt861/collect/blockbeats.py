"""BlockBeats (律动) newsflash: Chinese crypto flash news.

Endpoint and response shape follow the open-source BlockBeats MCP client
(``https://api.theblockbeats.news/v1/open-api/open-flash``, parameters ``page``,
``size``, ``type``, ``lang``; response ``{"status": 0, "data": {"data": [...]}}`` with
``id``, ``title``, ``content``, ``link`` and ``create_time`` in Unix seconds).

That open endpoint is gone: its host no longer resolves (checked 2026-12-10), so the
source is switched off in ``sources.yaml``. BlockBeats now serves newsflashes through a
Pro API that needs a key (see the note there).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime

from ..clock import UTC, utc_now
from ..config import SourceConfig
from ..store.news_db import IngestStats, Item, SourceState
from ..textnorm import canonical_url, html_to_text
from .base import FetchError, FetchResult
from .http import HttpClient


class BlockBeatsCollector:
    kind = "blockbeats"

    def __init__(
        self,
        source: SourceConfig,
        http: HttpClient,
        now_fn: Callable[[], datetime] = utc_now,
    ) -> None:
        if not source.url:
            raise ValueError(f"{source.id}: blockbeats source without a url")
        self.source = source
        self.http = http
        self.now_fn = now_fn
        options = source.options
        self.size = int(options.get("size", 50))
        self.pages = int(options.get("pages", 2))
        self.flash_type = str(options.get("type", "push"))

    def fetch(self, state: SourceState) -> FetchResult:
        items: list[Item] = []
        for page in range(1, self.pages + 1):
            params = {
                "page": str(page),
                "size": str(self.size),
                "type": self.flash_type,
                "lang": self.source.lang or "cn",
            }
            response = self.http.get(self.source.url, params=params)
            if response.status != 200:
                raise FetchError(f"HTTP {response.status}", http_status=response.status)
            batch = parse_flash(response.content, lang=self.source.lang)
            items.extend(batch)
            if len(batch) < self.size:
                break
        return FetchResult(items, self.now_fn(), 200, state=state)

    def possible_gap(
        self, result: FetchResult, stats: IngestStats, last_ok_at: datetime | None
    ) -> bool:
        return stats.n_seen > 0 and stats.n_known == 0


def parse_flash(content: bytes, *, lang: str | None = None) -> list[Item]:
    try:
        payload = json.loads(content)
    except ValueError:
        raise FetchError("BlockBeats did not return JSON") from None
    if not isinstance(payload, dict):
        raise FetchError("unexpected BlockBeats response")
    status = payload.get("status")
    if status not in (0, "0"):
        raise FetchError(f"BlockBeats status {status!r}: {payload.get('message')!r}")
    data = payload.get("data") or {}
    rows = data.get("data") if isinstance(data, dict) else data
    items: list[Item] = []
    for row in rows or []:
        if not isinstance(row, dict) or row.get("id") in (None, ""):
            continue
        title = html_to_text(row.get("title"))
        text = html_to_text(row.get("content"))
        if not title and not text:
            continue
        published_at = None
        stamp = row.get("create_time")
        try:
            if stamp not in (None, ""):
                published_at = datetime.fromtimestamp(int(float(stamp)), UTC)
        except (TypeError, ValueError, OverflowError, OSError):
            published_at = None
        items.append(
            Item(
                key=str(row["id"]),
                title=title or text[:80],
                text=text,
                url=canonical_url(row.get("link")),
                lang=lang,
                published_at=published_at,
                extra={"flash_type": row.get("type")} if row.get("type") else {},
            )
        )
    return items
