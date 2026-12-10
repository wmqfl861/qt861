"""X (Twitter) posts from a watch list, through the official pay-per-use API v2.

Live collection polls ``GET /2/tweets/search/recent`` with ``from:`` queries and resumes
from the newest post id read for each account (``since_id``; kept per account, so a change
to the watch list, which packs the queries differently, keeps every resume point). Recent
search reaches back seven days, so an outage shorter than that loses nothing: the next poll
pages through the gap. That is why polling is used instead of the filtered stream, which
drops whatever arrives while it is disconnected. The cost per post read is the same either way.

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
#: Post ids are snowflakes: milliseconds since this epoch, shifted left by 22 bits.
SNOWFLAKE_EPOCH_MS = 1288834974657


def query_groups(
    usernames: Sequence[str], suffix: str = "-is:retweet -is:reply", max_length: int = 512
) -> list[tuple[str, tuple[str, ...]]]:
    """Pack ``from:`` operators into as few queries as the length limit allows; each query
    with the accounts it covers (lower case).

    ``(from:a OR from:b) -is:retweet -is:reply``: the OR group is parenthesised because
    AND binds tighter than OR in X's query language.
    """
    if not usernames:
        return []
    tail = f" {suffix}".rstrip() if suffix else ""
    groups: list[tuple[str, tuple[str, ...]]] = []
    group: list[str] = []

    def render(names: list[str]) -> str:
        inner = " OR ".join(f"from:{name}" for name in names)
        return f"({inner}){tail}" if len(names) > 1 else f"{inner}{tail}"

    def close(names: list[str]) -> None:
        groups.append((render(names), tuple(name.lower() for name in names)))

    for name in usernames:
        candidate = group + [name]
        if group and len(render(candidate)) > max_length:
            close(group)
            group = [name]
        else:
            group = candidate
        if len(render(group)) > max_length:
            raise ValueError(f"query for {name!r} alone exceeds {max_length} characters")
    if group:
        close(group)
    return groups


def build_queries(
    usernames: Sequence[str], suffix: str = "-is:retweet -is:reply", max_length: int = 512
) -> list[str]:
    """The query texts of :func:`query_groups`."""
    return [query for query, _ in query_groups(usernames, suffix, max_length)]


def post_time(post_id: str | None) -> datetime | None:
    """When a post was created, read from its id."""
    try:
        return datetime.fromtimestamp(((int(str(post_id)) >> 22) + SNOWFLAKE_EPOCH_MS) / 1000, tz=UTC)
    except (TypeError, ValueError, OverflowError):
        return None


def _later_id(a: str | None, b: str | None) -> str | None:
    if not a or not b:
        return a or b
    return a if int(a) >= int(b) else b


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
    oldest_id: str | None = None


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
            oldest_id=meta.get("oldest_id"),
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
        self.groups = query_groups(
            [account.username for account in self.accounts],
            self.query_suffix,
            self.max_query_length,
        )
        self.queries = [query for query, _ in self.groups]

    @classmethod
    def from_config(
        cls, source: SourceConfig, http: HttpClient, config: CollectConfig, **kwargs
    ) -> XCollector:
        path = Path(source.options["watchlist"])
        if not path.is_absolute():
            path = config.base_dir / path
        return cls(source, http, accounts=load_watchlist(path), **kwargs)

    def _resume_points(self, cursor: dict) -> dict[str, str]:
        """Newest post id read per account (lower-case username).

        Cursors written before resume points were kept per account hold one id per query
        text: an id whose query still exists goes to its accounts; ids of queries that no
        longer exist give the oldest of them to every account still without one, so a
        changed list never skips posts.
        """
        points = {str(k).lower(): str(v) for k, v in (cursor.get("since_id_by_account") or {}).items() if v}
        legacy = {k: str(v) for k, v in (cursor.get("since_id") or {}).items() if v}
        if legacy:
            current = {_query_key(query): names for query, names in self.groups}
            for key, since in legacy.items():
                for name in current.get(key, ()):
                    points.setdefault(name, since)
            orphans = [since for key, since in legacy.items() if key not in current]
            if orphans:
                floor = min(orphans, key=int)
                for _, names in self.groups:
                    for name in names:
                        points.setdefault(name, floor)
        return points

    def fetch(self, state: SourceState) -> FetchResult:
        if self.client is None:
            raise FetchError("X_BEARER_TOKEN is not set: X collection is off until it is")
        now = self.now_fn()
        cursor = dict(state.cursor or {})
        resume = self._resume_points(cursor)
        items: list[Item] = []
        gap = False
        for query, names in self.groups:
            params: dict = {"query": query, "max_results": str(self.max_results)}
            known = [resume[name] for name in names if name in resume]
            if known:
                # The oldest resume point of the query's accounts: none of them misses a post.
                params["since_id"] = min(known, key=int)
            else:
                start = now - timedelta(hours=min(self.bootstrap_hours, 24 * 6.9))
                params["start_time"] = start.strftime("%Y-%m-%dT%H:%M:%SZ")
            newest: str | None = None
            oldest: str | None = None
            pages = 0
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
                oldest = page.oldest_id or oldest
                if not page.next_token:
                    break
                if pages >= self.max_pages:
                    # Move on anyway, or every poll would read (and pay for) the same newest
                    # pages again; what lies between is a gap for a history download.
                    gap = True
                    since = params.get("since_id")
                    logger.warning(
                        "%s: stopped after %d pages; posts of %s between %s and %s UTC were not read",
                        self.source.id, pages, ", ".join(names),
                        post_time(since) or params.get("start_time"), post_time(oldest))
                    break
                params = {**params, "next_token": page.next_token}
            if newest:
                for name in names:
                    resume[name] = _later_id(newest, resume.get(name)) or newest
        cursor.pop("since_id", None)
        # Accounts taken off the list are forgotten: if one comes back, it starts afresh.
        listed = {name for _, names in self.groups for name in names}
        cursor["since_id_by_account"] = {name: since for name, since in resume.items() if name in listed}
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


# ------------------------------------------------------------------- accounts


@dataclass
class AccountCheck:
    """Watch-list accounts looked up on X."""

    #: Username (lower case) -> user id, for every account found.
    found: dict[str, str]
    #: Usernames X does not know (any more).
    missing: list[str]
    #: Old username -> current one, for missing accounts whose id is known from before.
    renamed: dict[str, str]

    def describe(self) -> str:
        text = f"{len(self.found)} found"
        if self.renamed:
            text += ", RENAMED " + ", ".join(f"@{old} -> @{new}" for old, new in self.renamed.items())
        gone = [name for name in self.missing if name not in self.renamed]
        if gone:
            text += ", MISSING " + ", ".join(f"@{name}" for name in gone)
        return text


def _users(http: HttpClient, token: str, url: str, params: dict) -> list[dict]:
    response = http.get(url, params={**params, "user.fields": USER_FIELDS},
                        headers={"Authorization": f"Bearer {token}"})
    if response.status != 200:
        # An expired token or an empty balance is not "every account is missing".
        detail = response.content[:300].decode("utf-8", errors="replace")
        raise FetchError(f"X API HTTP {response.status}: {detail}", http_status=response.status)
    try:
        payload = json.loads(response.content or b"{}")
    except ValueError:
        raise FetchError("X API returned invalid JSON") from None
    return [user for user in payload.get("data") or [] if isinstance(user, dict)]


def check_accounts(http: HttpClient, token: str, usernames: Sequence[str], known_ids: dict[str, str] | None = None,
                   *, base_url: str = DEFAULT_BASE_URL) -> AccountCheck:
    """Look the accounts up by username (billed per user). ``from:`` queries match nothing
    once an account is renamed, without any error: a missing account whose id is known from
    an earlier check is looked up by id, which tells a rename from a deleted account."""
    base = base_url.rstrip("/")
    found: dict[str, str] = {}
    missing: list[str] = []
    for i in range(0, len(usernames), 100):
        chunk = list(usernames[i : i + 100])
        users = {str(u.get("username", "")).lower(): u for u in _users(http, token, f"{base}/users/by",
                                                                         {"usernames": ",".join(chunk)})}
        for name in chunk:
            user = users.get(name.lower())
            if user and user.get("id"):
                found[name.lower()] = str(user["id"])
            else:
                missing.append(name)
    renamed: dict[str, str] = {}
    by_id = {known_ids[name.lower()]: name for name in missing if (known_ids or {}).get(name.lower())}
    ids = list(by_id)
    for i in range(0, len(ids), 100):
        for user in _users(http, token, f"{base}/users", {"ids": ",".join(ids[i : i + 100])}):
            old = by_id.get(str(user.get("id")))
            if old and user.get("username"):
                renamed[old] = str(user["username"])
    return AccountCheck(found, missing, renamed)


def account_ids_path(news_dir: Path) -> Path:
    return Path(news_dir) / "x_accounts.json"


def _account_file(news_dir: Path) -> dict:
    path = account_ids_path(news_dir)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def load_account_ids(news_dir: Path) -> dict[str, str]:
    return dict(_account_file(news_dir).get("ids") or {})


def last_account_check(news_dir: Path) -> datetime | None:
    checked = _account_file(news_dir).get("checked_at")
    return from_iso(checked) if checked else None


def save_account_ids(news_dir: Path, check: AccountCheck, now: datetime) -> None:
    """Ids of the accounts found, keeping the ids of missing ones for the next rename check."""
    ids = load_account_ids(news_dir)
    ids.update(check.found)
    path = account_ids_path(news_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps({"checked_at": now.astimezone(UTC).isoformat(), "ids": ids}, indent=1,
                               sort_keys=True), encoding="utf-8")
    os.replace(temp, path)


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

    ``max_posts`` stops the run once that many posts were read (a spending cap). Progress
    is kept in the archive per query and window (source state ``<source_id>#backfill``):
    the same command run again resumes below the oldest post already stored, and a
    finished query is not read, nor billed, again.
    """
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start and end must be timezone-aware")
    queries = build_queries([a.username for a in accounts], query_suffix, max_query_length)
    first = start.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    last = end.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    progress_id = f"{source_id}#backfill"
    progress = dict(store.get_state(progress_id).cursor or {})

    def note(key: str, query: str, **values) -> None:
        progress[key] = {"query": query[:200], "start": first, "end": last, **values}
        store.set_state(progress_id, SourceState(cursor=progress), now_fn())

    total = IngestStats()
    for query in queries:
        key = _query_key(f"{query}|{first}|{last}")
        done = progress.get(key) or {}
        if done.get("done"):
            logger.info("backfill: already done for %s .. %s: %s", first, last, query[:80])
            continue
        params: dict = {"query": query, "max_results": "500", "start_time": first}
        if done.get("until_id"):
            params["until_id"] = done["until_id"]  # at most one of end_time and until_id
            logger.info("backfill: resuming below post %s (%s)", done["until_id"], post_time(done["until_id"]))
        else:
            params["end_time"] = last
        while True:
            if max_posts is not None and client.posts_read >= max_posts:
                logger.warning("backfill stopped at the cap of %d posts; run it again to resume", max_posts)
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
                note(key, query, done=True)
                break
            if page.oldest_id:
                note(key, query, done=False, until_id=page.oldest_id)
            params = {**params, "next_token": page.next_token}
    return total


def parse_day(value: str) -> datetime:
    """``YYYY-MM-DD`` (UTC midnight) or a full ISO timestamp."""
    if len(value) == 10:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
    return from_iso(value)
