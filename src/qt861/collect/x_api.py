"""X (Twitter) posts from a watch list, through the official pay-per-use API v2.

Live collection polls ``GET /2/tweets/search/recent`` with ``from:`` queries and resumes
from the newest post id it has archived (``since_id``). Recent search reaches back seven
days, so an outage shorter than that loses nothing: the next poll pages through the gap.
That is why polling is used instead of the filtered stream, which drops whatever arrives
while it is disconnected. The cost per post read is the same either way.

History comes from ``GET /2/tweets/search/all`` (full archive), see :func:`backfill_x`.

Costs (pay-per-use, docs.x.com pricing page, checked 2026-12-09): 0.005 USD per post read,
the same post read twice in one UTC day is billed once. :func:`estimate_backfill_cost`
prints the bill before anything is fetched.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from ..clock import UTC, from_iso, utc_now
from ..config import CollectConfig, SourceConfig, WatchedAccount, load_watchlist
from ..store.news_db import IngestStats, Item, NewsStore, SourceState
from ..textnorm import normalize_ws
from .base import FetchError, FetchResult
from .http import HttpClient

logger = logging.getLogger("qt861.collect.x")

DEFAULT_BASE_URL = "https://api.x.com/2"
TWEET_FIELDS = (
    "id,text,created_at,author_id,lang,conversation_id,public_metrics,"
    "referenced_tweets,edit_history_tweet_ids,note_tweet,entities"
)
USER_FIELDS = "id,username,name,verified"
#: Price per post read in USD (pay-per-use).
PRICE_PER_POST = 0.005
#: Recent search reaches back this far; a longer outage leaves a hole.
RECENT_WINDOW = timedelta(days=7)


def build_queries(
    usernames: Sequence[str], suffix: str = "-is:retweet -is:reply", max_length: int = 512
) -> list[str]:
    """Pack ``from:`` operators into as few queries as the length limit allows.

    ``(from:a OR from:b) -is:retweet -is:reply``: the OR group is parenthesised because
    AND binds tighter than OR in X's query language.
    """
    if not usernames:
        return []
    tail = f" {suffix}".rstrip() if suffix else ""
    queries: list[str] = []
    group: list[str] = []

    def render(names: list[str]) -> str:
        inner = " OR ".join(f"from:{name}" for name in names)
        return f"({inner}){tail}" if len(names) > 1 else f"{inner}{tail}"

    for name in usernames:
        candidate = group + [name]
        if group and len(render(candidate)) > max_length:
            queries.append(render(group))
            group = [name]
        else:
            group = candidate
        if len(render(group)) > max_length:
            raise ValueError(f"query for {name!r} alone exceeds {max_length} characters")
    if group:
        queries.append(render(group))
    return queries


def _query_key(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()[:12]


def posts_to_items(payload: dict) -> list[Item]:
    """Turn one search response page into archive items.

    An edited post gets a new id; ``edit_history_tweet_ids[0]`` is the original, so the
    item key is that original id and an edit becomes a new version of the same item.
    """
    users = {
        user.get("id"): user
        for user in (payload.get("includes") or {}).get("users") or []
        if isinstance(user, dict)
    }
    items: list[Item] = []
    for post in payload.get("data") or []:
        if not isinstance(post, dict) or not post.get("id"):
            continue
        post_id = str(post["id"])
        history = [str(x) for x in post.get("edit_history_tweet_ids") or [] if x]
        key = history[0] if history else post_id
        user = users.get(post.get("author_id")) or {}
        username = user.get("username") or str(post.get("author_id") or "unknown")
        note = post.get("note_tweet") or {}
        text = normalize_ws(note.get("text") or post.get("text") or "")
        if not text:
            continue
        created = post.get("created_at")
        published_at = from_iso(created) if isinstance(created, str) and created else None
        extra = {
            "post_id": post_id,
            "author_id": post.get("author_id"),
            "username": username,
            "conversation_id": post.get("conversation_id"),
        }
        for name in ("public_metrics", "referenced_tweets", "entities"):
            if post.get(name):
                extra[name] = post[name]
        if len(history) > 1:
            extra["edit_history_tweet_ids"] = history
        items.append(
            Item(
                key=key,
                title=f"@{username}: {text[:140]}",
                text=text,
                url=f"https://x.com/{username}/status/{post_id}",
                author=username,
                lang=post.get("lang"),
                published_at=published_at,
                extra=extra,
            )
        )
    return items


@dataclass
class _PageResult:
    items: list[Item]
    newest_id: str | None
    next_token: str | None
    result_count: int


class XClient:
    """Thin wrapper over the two search endpoints. Raises :class:`FetchError`."""

    def __init__(
        self,
        http: HttpClient,
        token: str,
        base_url: str = DEFAULT_BASE_URL,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
        min_interval: float = 1.05,
    ) -> None:
        if not token:
            raise ValueError("X bearer token is empty")
        self.http = http
        self.token = token
        self.base_url = base_url.rstrip("/")
        self.sleep_fn = sleep_fn
        #: Full-archive search allows one request per second.
        self.min_interval = min_interval
        self._last_request = 0.0
        self.posts_read = 0

    def search(self, endpoint: str, params: dict) -> _PageResult:
        wait = self.min_interval - (time.monotonic() - self._last_request)
        if wait > 0:
            self.sleep_fn(wait)
        self._last_request = time.monotonic()
        query = {
            "tweet.fields": TWEET_FIELDS,
            "expansions": "author_id",
            "user.fields": USER_FIELDS,
            **params,
        }
        response = self.http.get(
            f"{self.base_url}/tweets/search/{endpoint}",
            params=query,
            headers={"Authorization": f"Bearer {self.token}"},
        )
        if response.status != 200:
            detail = response.content[:300].decode("utf-8", errors="replace")
            raise FetchError(f"X API HTTP {response.status}: {detail}", http_status=response.status)
        try:
            payload = json.loads(response.content)
        except ValueError:
            raise FetchError("X API returned invalid JSON") from None
        meta = payload.get("meta") or {}
        items = posts_to_items(payload)
        self.posts_read += int(meta.get("result_count") or len(payload.get("data") or []))
        return _PageResult(
            items=items,
            newest_id=meta.get("newest_id"),
            next_token=meta.get("next_token"),
            result_count=int(meta.get("result_count") or 0),
        )


class XCollector:
    """Polls recent search for every account of a watch list."""

    kind = "x"

    def __init__(
        self,
        source: SourceConfig,
        http: HttpClient,
        now_fn: Callable[[], datetime] = utc_now,
        *,
        accounts: Sequence[WatchedAccount],
        token: str | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        options = source.options
        self.source = source
        self.now_fn = now_fn
        self.accounts = tuple(accounts)
        self.query_suffix = str(options.get("query_suffix", "-is:retweet -is:reply"))
        self.max_query_length = int(options.get("max_query_length", 512))
        self.max_results = int(options.get("max_results", 100))
        self.max_pages = int(options.get("max_pages", 50))
        #: On the very first poll, how far back to start (recent search allows 7 days).
        self.bootstrap_hours = float(options.get("bootstrap_hours", 24))
        token = token or os.environ.get(str(options.get("token_env", "X_BEARER_TOKEN")))
        self.client = XClient(
            http, token or "", str(options.get("base_url", DEFAULT_BASE_URL)),
            sleep_fn=sleep_fn, min_interval=float(options.get("min_interval", 1.05)),
        ) if token else None
        self.queries = build_queries(
            [account.username for account in self.accounts],
            self.query_suffix,
            self.max_query_length,
        )

    @classmethod
    def from_config(
        cls, source: SourceConfig, http: HttpClient, config: CollectConfig, **kwargs
    ) -> XCollector:
        path = Path(source.options["watchlist"])
        if not path.is_absolute():
            path = config.base_dir / path
        return cls(source, http, accounts=load_watchlist(path), **kwargs)

    def fetch(self, state: SourceState) -> FetchResult:
        if self.client is None:
            raise FetchError("X_BEARER_TOKEN is not set: X collection is off until it is")
        now = self.now_fn()
        cursor = dict(state.cursor or {})
        since_ids: dict = dict(cursor.get("since_id") or {})
        items: list[Item] = []
        gap = False
        for query in self.queries:
            key = _query_key(query)
            params: dict = {"query": query, "max_results": str(self.max_results)}
            if since_ids.get(key):
                params["since_id"] = since_ids[key]
            else:
                start = now - timedelta(hours=min(self.bootstrap_hours, 24 * 6.9))
                params["start_time"] = start.strftime("%Y-%m-%dT%H:%M:%SZ")
            newest: str | None = None
            pages = 0
            complete = True
            while True:
                try:
                    page = self.client.search("recent", params)
                except FetchError as exc:
                    if exc.http_status != 400 or "since_id" not in params or pages:
                        raise
                    # The resume point fell out of the 7-day window: restart from the
                    # oldest reachable instant and record the hole.
                    logger.warning("%s: since_id rejected (%s); restarting", self.source.id, exc)
                    params = {k: v for k, v in params.items() if k != "since_id"}
                    start = now - timedelta(days=6.9)
                    params["start_time"] = start.strftime("%Y-%m-%dT%H:%M:%SZ")
                    gap = True
                    page = self.client.search("recent", params)
                pages += 1
                items.extend(page.items)
                if page.newest_id and newest is None:
                    newest = page.newest_id  # the first page holds the newest posts
                if not page.next_token:
                    break
                if pages >= self.max_pages:
                    complete = False
                    gap = True
                    logger.warning("%s: stopped after %d pages", self.source.id, pages)
                    break
                params = {**params, "next_token": page.next_token}
            if newest and complete:
                since_ids[key] = newest
        cursor["since_id"] = since_ids
        received_at = self.now_fn()
        return FetchResult(
            items, received_at, 200, state=SourceState(cursor=cursor), truncated=gap
        )

    def possible_gap(
        self, result: FetchResult, stats: IngestStats, last_ok_at: datetime | None
    ) -> bool:
        if result.truncated:
            return True
        return last_ok_at is not None and result.received_at - last_ok_at > RECENT_WINDOW


# ------------------------------------------------------------------- backfill


@dataclass(frozen=True)
class BackfillEstimate:
    accounts: int
    days: float
    posts_per_account_year: float
    expected_posts: int
    expected_cost_usd: float

    def describe(self) -> str:
        return (
            f"{self.accounts} accounts x {self.days:.0f} days at about "
            f"{self.posts_per_account_year:.0f} posts per account-year: "
            f"~{self.expected_posts:,} posts, ~{self.expected_cost_usd:,.0f} USD "
            f"at {PRICE_PER_POST} USD per post"
        )


def estimate_backfill_cost(
    accounts: int, start: datetime, end: datetime, posts_per_account_year: float = 3000
) -> BackfillEstimate:
    days = max(0.0, (end - start).total_seconds() / 86400)
    posts = int(accounts * posts_per_account_year * days / 365.25)
    return BackfillEstimate(accounts, days, posts_per_account_year, posts, posts * PRICE_PER_POST)


def backfill_x(
    store: NewsStore,
    client: XClient,
    source_id: str,
    accounts: Iterable[WatchedAccount],
    start: datetime,
    end: datetime,
    *,
    query_suffix: str = "-is:retweet -is:reply",
    max_query_length: int = 1024,
    max_posts: int | None = None,
    now_fn: Callable[[], datetime] = utc_now,
) -> IngestStats:
    """Full-archive search for ``[start, end)``, stored as ``backfill`` items.

    ``max_posts`` stops the run once that many posts were read (a spending cap).
    Re-running is safe: items already archived are not duplicated, but they are read and
    billed again, so resume with a later ``start`` instead of repeating a window.
    """
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start and end must be timezone-aware")
    queries = build_queries([a.username for a in accounts], query_suffix, max_query_length)
    total = IngestStats()
    for query in queries:
        params: dict = {
            "query": query,
            "max_results": "500",
            "start_time": start.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_time": end.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        while True:
            if max_posts is not None and client.posts_read >= max_posts:
                logger.warning("backfill stopped at the cap of %d posts", max_posts)
                return total
            page = client.search("all", params)
            stats = store.record_items(
                source_id, page.items, seen_at=now_fn(), ingest_mode="backfill"
            )
            total = IngestStats(
                total.n_seen + stats.n_seen,
                total.n_new + stats.n_new,
                total.n_changed + stats.n_changed,
                total.n_unchanged + stats.n_unchanged,
            )
            if not page.next_token:
                break
            params = {**params, "next_token": page.next_token}
    return total


def parse_day(value: str) -> datetime:
    """``YYYY-MM-DD`` (UTC midnight) or a full ISO timestamp."""
    if len(value) == 10:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
    return from_iso(value)
