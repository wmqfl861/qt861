from __future__ import annotations

from pathlib import Path

import pytest

from qt861.collect.base import FetchError
from qt861.collect.blockbeats import BlockBeatsCollector, parse_flash
from qt861.collect.gdelt import GdeltCollector, backfill_gdelt, parse_artlist, parse_timeline
from qt861.collect.rss import RssCollector, parse_feed
from qt861.collect.runner import Runner
from qt861.collect.status import build_status, gate_passed
from qt861.collect.x_api import (
    XClient,
    XCollector,
    backfill_x,
    build_queries,
    estimate_backfill_cost,
    posts_to_items,
)
from qt861.config import SourceConfig, WatchedAccount
from qt861.store.news_db import NewsStore, SourceState

from conftest import FIXTURES, Clock, FakeHttp, response, ts


def rss_source(**kw) -> SourceConfig:
    return SourceConfig(id="feed", kind="rss", name="Feed", category="media", interval_seconds=300, url="https://example.com/rss", **kw)


# ------------------------------------------------------------------------ RSS


def test_parse_feed_cleans_html_and_urls():
    items = parse_feed((FIXTURES / "feed.xml").read_bytes())
    assert [i.title for i in items] == ["Bitcoin ETF inflows hit & record", "Fed holds rates"]
    first = items[0]
    assert first.key == "https://example.com/a"
    assert first.url == "https://example.com/a?id=1"
    assert first.text == "Spot bitcoin ETFs took in $1.2bn."
    assert first.lang == "en"
    assert first.published_at == ts("2026-12-09 09:30")
    assert first.extra["tags"] == ["ETF"]


def test_parse_feed_rejects_garbage():
    with pytest.raises(FetchError):
        parse_feed(b"<html><body>not a feed</body></html>")


def test_rss_conditional_request_and_304(clock):
    seen = {}

    def handler(url, params, headers):
        seen.update(headers)
        if headers.get("If-None-Match") == '"v1"':
            return response(b"", status=304)
        return response((FIXTURES / "feed.xml").read_bytes(), headers={"ETag": '"v1"'})

    collector = RssCollector(rss_source(), FakeHttp(handler), now_fn=clock)
    first = collector.fetch(SourceState())
    assert len(first.items) == 2 and first.state.etag == '"v1"'
    second = collector.fetch(first.state)
    assert second.not_modified and second.items == []
    assert seen["If-None-Match"] == '"v1"'


# ---------------------------------------------------------------------- GDELT


GDELT_BODY = {
    "articles": [
        {"url": "https://news.example/x?utm_campaign=a", "title": "Bitcoin rallies", "seendate": "20261209T091500Z",
         "domain": "news.example", "language": "English", "sourcecountry": "United States"},
        {"url": "https://news.example/x", "title": "duplicate url", "seendate": "20261209T091600Z"},
        {"url": "https://cn.example/y", "title": "比特币上涨", "seendate": "20261209T092000Z", "language": "Chinese"},
    ]
}


def test_parse_artlist():
    items = parse_artlist(__import__("json").dumps(GDELT_BODY).encode())
    assert [i.title for i in items] == ["Bitcoin rallies", "比特币上涨"]
    assert items[0].published_at == ts("2026-12-09 09:15")
    assert items[0].lang == "en" and items[1].lang == "zh"
    with pytest.raises(FetchError):
        parse_artlist(b"Your query was too short")


def test_gdelt_gap_detection(clock):
    source = SourceConfig(id="g", kind="gdelt", name="g", category="index", interval_seconds=900,
                          query="bitcoin", timespan_minutes=60, max_records=2)
    collector = GdeltCollector(source, FakeHttp(lambda *a: response(GDELT_BODY)), now_fn=clock)
    result = collector.fetch(SourceState())
    assert result.truncated  # 2 items == max_records
    from qt861.store.news_db import IngestStats
    assert collector.possible_gap(result, IngestStats(), None)


def test_gdelt_full_page_is_judged_on_raw_rows(clock):
    # 3 rows come back, one is a duplicate URL: the page was still full.
    source = SourceConfig(id="g", kind="gdelt", name="g", category="index", interval_seconds=900,
                          query="bitcoin", timespan_minutes=60, max_records=3)
    collector = GdeltCollector(source, FakeHttp(lambda *a: response(GDELT_BODY)), now_fn=clock)
    result = collector.fetch(SourceState())
    assert len(result.items) == 2 and result.truncated


def test_http_errors_never_carry_keys():
    import requests

    from qt861.collect.http import HttpClient, redact

    url = "https://api.stlouisfed.org/fred/series/observations?series_id=PAYEMS&api_key=abc123secret&file_type=json"
    assert "abc123secret" not in redact(f"Max retries exceeded with url: {url} (Caused by ...)")
    assert "api_key=***" in redact("api_key=abc123secret&x=1")

    class Broken(requests.Session):
        def get(self, *args, **kwargs):
            raise requests.ConnectionError(f"HTTPSConnectionPool: Max retries exceeded with url: {url}")

    client = HttpClient(session=Broken(), retries=0)
    with pytest.raises(FetchError) as info:
        client.get("https://api.stlouisfed.org/fred/series/observations", params={"api_key": "abc123secret"})
    assert "abc123secret" not in str(info.value) and "stlouisfed.org" in str(info.value)
    with pytest.raises(FetchError) as info:
        client.download(url, Path("/nonexistent/x"))
    assert "abc123secret" not in str(info.value)


def test_gdelt_backfill_splits_full_windows(tmp_path):
    source = SourceConfig(id="g", kind="gdelt", name="g", category="index", interval_seconds=900,
                          query="bitcoin", timespan_minutes=60, max_records=2)
    calls = []

    def handler(url, params, headers):
        calls.append((params["startdatetime"], params["enddatetime"]))
        if params["startdatetime"] == "20261201000000" and params["enddatetime"] == "20261201060000":
            return response(GDELT_BODY)  # full: 2 unique items == max_records -> split
        return response({"articles": [{"url": f"https://n/{params['startdatetime']}", "title": "t",
                                        "seendate": params["startdatetime"][:8] + "T" + params["startdatetime"][8:] + "Z"}]})

    store = NewsStore(tmp_path / "n.db")
    from qt861.store.news_db import SourceRecord
    store.register_source(SourceRecord("g", "gdelt", "g", "index"), ts("2026-12-01 00:00"))
    requests_made, new = backfill_gdelt(store, FakeHttp(handler), source, ts("2026-12-01 00:00"), ts("2026-12-01 12:00"),
                                        sleep_fn=lambda s: None)
    assert calls[0] == ("20261201000000", "20261201060000")
    assert ("20261201000000", "20261201030000") in calls and ("20261201030000", "20261201060000") in calls
    assert requests_made == 4 and new == 3
    store.close()


def test_parse_timeline():
    body = {"timeline": [{"series": "Article Count", "data": [
        {"date": "20261201T000000Z", "value": 12, "norm": 3456},
        {"date": "20261201T001500Z", "value": 7, "norm": 3400}]}]}
    rows = parse_timeline(__import__("json").dumps(body).encode())
    assert rows[0] == (ts("2026-12-01 00:00"), 12.0, 3456.0)
    assert len(rows) == 2


# ----------------------------------------------------------------- BlockBeats


def test_parse_flash():
    body = {"status": 0, "data": {"data": [
        {"id": 101, "title": "<b>某机构</b>增持比特币", "content": "<p>内容</p>", "link": "https://www.theblockbeats.info/flash/101", "create_time": "1765270800"},
        {"id": "", "title": "no id"},
    ]}}
    items = parse_flash(__import__("json").dumps(body).encode(), lang="cn")
    assert len(items) == 1
    assert items[0].key == "101" and items[0].title == "某机构增持比特币" and items[0].text == "内容"
    assert items[0].published_at == ts("2025-12-09 09:00")
    with pytest.raises(FetchError):
        parse_flash(b'{"status": 1, "message": "bad"}')


def test_blockbeats_pages_until_short_page(clock):
    source = SourceConfig(id="bb", kind="blockbeats", name="bb", category="flash", interval_seconds=120,
                          url="https://api.example/open-flash", lang="cn", options={"size": 2, "pages": 3})
    pages = {"1": [1, 2], "2": [3]}

    def handler(url, params, headers):
        rows = [{"id": i, "title": f"t{i}", "content": "c", "create_time": "1765270800"} for i in pages.get(params["page"], [])]
        return response({"status": 0, "data": {"data": rows}})

    http = FakeHttp(handler)
    result = BlockBeatsCollector(source, http, now_fn=clock).fetch(SourceState())
    assert [i.key for i in result.items] == ["1", "2", "3"]
    assert len(http.calls) == 2


# --------------------------------------------------------------------------- X


def test_build_queries_respects_length_and_groups():
    names = [f"user{i:02d}" for i in range(40)]
    queries = build_queries(names, "-is:retweet -is:reply", 120)
    assert all(len(q) <= 120 for q in queries)
    joined = " ".join(queries)
    assert all(f"from:{n}" in joined for n in names)
    assert queries[0].startswith("(from:user00 OR from:user01")
    assert queries[0].endswith(") -is:retweet -is:reply")
    assert build_queries(["solo"], "", 50) == ["from:solo"]


def test_posts_to_items_maps_edits_to_original_key():
    payload = {
        "data": [
            {"id": "200", "text": "edited text", "author_id": "1", "created_at": "2026-12-09T09:00:00.000Z",
             "edit_history_tweet_ids": ["100", "200"], "lang": "en"},
            {"id": "300", "text": "short", "author_id": "1", "created_at": "2026-12-09T09:05:00.000Z",
             "note_tweet": {"text": "the long version of the post"}},
        ],
        "includes": {"users": [{"id": "1", "username": "saylor", "name": "Michael Saylor"}]},
        "meta": {"result_count": 2, "newest_id": "300"},
    }
    items = posts_to_items(payload)
    assert items[0].key == "100" and items[0].extra["post_id"] == "200"
    assert items[0].url == "https://x.com/saylor/status/200"
    assert items[1].text == "the long version of the post"
    assert items[1].published_at == ts("2026-12-09 09:05")


def _x_source(**options) -> SourceConfig:
    return SourceConfig(id="x_btc", kind="x", name="X", category="social", interval_seconds=180,
                        options={"watchlist": "w.yaml", **options})


ACCOUNTS = [WatchedAccount("saylor", "Michael Saylor", "corp", "2026-12-09"),
            WatchedAccount("glassnode", "Glassnode", "onchain", "2026-12-09")]


def test_x_collector_resumes_from_since_id_and_paginates(clock):
    calls = []

    def handler(url, params, headers):
        calls.append(dict(params))
        assert headers["Authorization"] == "Bearer TOKEN"
        if "since_id" not in params and "next_token" not in params:
            return response({"data": [{"id": "12", "text": "a", "author_id": "1"}],
                             "includes": {"users": [{"id": "1", "username": "saylor"}]},
                             "meta": {"result_count": 1, "newest_id": "12", "next_token": "p2"}})
        if params.get("next_token") == "p2":
            return response({"data": [{"id": "11", "text": "b", "author_id": "1"}],
                             "meta": {"result_count": 1, "newest_id": "11"}})
        assert params["since_id"] == "12"
        return response({"meta": {"result_count": 0}})

    collector = XCollector(_x_source(), FakeHttp(handler), now_fn=clock, accounts=ACCOUNTS, token="TOKEN",
                           sleep_fn=lambda s: None)
    first = collector.fetch(SourceState())
    assert [i.key for i in first.items] == ["12", "11"]
    assert "start_time" in calls[0] and calls[0]["query"] == "(from:saylor OR from:glassnode) -is:retweet -is:reply"
    assert not first.truncated
    second = collector.fetch(first.state)
    assert second.items == [] and calls[-1]["since_id"] == "12"


def test_x_collector_recovers_when_since_id_is_too_old(clock):
    def handler(url, params, headers):
        if "since_id" in params:
            return response({"title": "Invalid Request"}, status=400)
        return response({"meta": {"result_count": 0}})

    collector = XCollector(_x_source(), FakeHttp(handler), now_fn=clock, accounts=ACCOUNTS, token="TOKEN",
                           sleep_fn=lambda s: None)
    state = SourceState(cursor={"since_id": {k: "1" for k in ["ignored"]}})
    # Use the real key so the old since_id is sent.
    from qt861.collect.x_api import _query_key
    state = SourceState(cursor={"since_id": {_query_key(collector.queries[0]): "1"}})
    result = collector.fetch(state)
    assert result.truncated  # reported as a possible gap


def _post_id(when: str) -> str:
    """A snowflake id for a creation time."""
    from qt861.collect.x_api import SNOWFLAKE_EPOCH_MS

    return str((int(ts(when).timestamp() * 1000) - SNOWFLAKE_EPOCH_MS) << 22)


def test_x_resume_points_survive_a_watch_list_change(clock):
    # Review L8: resume points were kept per query text; a list change repacked the
    # queries and restarted them 24 hours back, silently skipping a longer outage.
    calls = []

    def handler(url, params, headers):
        calls.append(dict(params))
        return response({"meta": {"result_count": 0}})

    old_point = _post_id("2026-12-06 00:00")  # three days before the clock
    from qt861.collect.x_api import _query_key

    collector = XCollector(_x_source(), FakeHttp(handler), now_fn=clock, accounts=ACCOUNTS, token="TOKEN",
                           sleep_fn=lambda s: None)
    # A cursor of the old kind (one id per query text) carries over to the accounts.
    state = SourceState(cursor={"since_id": {_query_key(collector.queries[0]): old_point}})
    first = collector.fetch(state)
    assert calls[-1]["since_id"] == old_point and not first.truncated
    assert first.state.cursor == {"since_id_by_account": {"saylor": old_point, "glassnode": old_point}}
    # One account added: a different query, still resumed from the old point, not 24 hours back.
    grown = [*ACCOUNTS, WatchedAccount("newacct", "New", "media", "2026-12-09")]
    changed = XCollector(_x_source(), FakeHttp(handler), now_fn=clock, accounts=grown, token="TOKEN",
                         sleep_fn=lambda s: None)
    assert changed.queries != collector.queries
    changed.fetch(first.state)
    assert calls[-1]["since_id"] == old_point and "start_time" not in calls[-1]
    # A cursor of the old kind whose query is gone: its oldest id is the floor for everyone.
    orphan = SourceState(cursor={"since_id": {"deadbeef0000": old_point}})
    changed.fetch(orphan)
    assert calls[-1]["since_id"] == old_point


def test_x_page_cap_moves_the_resume_point_on(clock):
    # Review: at max_pages the resume point stayed put, so every poll read (and paid for)
    # the same newest pages again.
    newest, older = _post_id("2026-12-09 11:00"), _post_id("2026-12-09 10:00")

    def handler(url, params, headers):
        return response({"data": [{"id": newest if "next_token" not in params else older, "text": "x",
                                   "author_id": "1"}],
                         "includes": {"users": [{"id": "1", "username": "saylor"}]},
                         "meta": {"result_count": 1, "newest_id": newest, "oldest_id": older, "next_token": "more"}})

    collector = XCollector(_x_source(max_pages=2), FakeHttp(handler), now_fn=clock, accounts=ACCOUNTS[:1],
                           token="TOKEN", sleep_fn=lambda s: None)
    result = collector.fetch(SourceState(cursor={"since_id_by_account": {"saylor": _post_id("2026-12-08 00:00")}}))
    assert result.truncated  # the skipped stretch is reported as a possible gap
    assert result.state.cursor["since_id_by_account"]["saylor"] == newest


def test_x_post_time_reads_the_snowflake():
    from qt861.collect.x_api import post_time

    assert post_time(_post_id("2026-12-09 10:30")) == ts("2026-12-09 10:30")
    assert post_time("not an id") is None


def test_x_account_check_tells_a_rename_from_a_deleted_account(tmp_path):
    # Review (unverified): a renamed account matches no "from:" query, without an error.
    from qt861.collect.x_api import (
        check_accounts,
        last_account_check,
        load_account_ids,
        save_account_ids,
    )

    def handler(url, params, headers):
        if url.endswith("/users/by"):
            names = params["usernames"].split(",")
            return response({"data": [{"id": "1", "username": "Saylor"}] if "saylor" in names else [],
                             "errors": [{"value": n} for n in names if n != "saylor"]})
        assert url.endswith("/users") and params["ids"] == "2"
        return response({"data": [{"id": "2", "username": "glassnode_new"}]})

    check = check_accounts(FakeHttp(handler), "TOKEN", ["saylor", "glassnode", "gone"], {"glassnode": "2"})
    assert check.found == {"saylor": "1"} and check.missing == ["glassnode", "gone"]
    assert check.renamed == {"glassnode": "glassnode_new"}
    assert check.describe() == "1 found, RENAMED @glassnode -> @glassnode_new, MISSING @gone"
    save_account_ids(tmp_path, check, ts("2026-12-09 00:00"))
    assert load_account_ids(tmp_path) == {"saylor": "1"} and last_account_check(tmp_path) == ts("2026-12-09 00:00")
    with pytest.raises(FetchError, match="HTTP 401"):
        check_accounts(FakeHttp(lambda *a: response({}, status=401)), "TOKEN", ["saylor"])


def test_x_collector_without_token_refuses(clock):
    collector = XCollector(_x_source(), FakeHttp(lambda *a: response({})), now_fn=clock, accounts=ACCOUNTS, token="")
    with pytest.raises(FetchError, match="X_BEARER_TOKEN"):
        collector.fetch(SourceState())


def test_x_backfill_stores_backfill_items_and_respects_cap(tmp_path):
    from qt861.store.news_db import SourceRecord
    store = NewsStore(tmp_path / "n.db")
    store.register_source(SourceRecord("x_btc", "x", "X", "social"), ts("2026-12-01 00:00"))
    pages = iter([
        {"data": [{"id": str(i), "text": f"p{i}", "author_id": "1", "created_at": "2025-01-01T00:00:00Z"} for i in range(5)],
         "includes": {"users": [{"id": "1", "username": "saylor"}]}, "meta": {"result_count": 5, "next_token": "n"}},
        {"data": [{"id": "9", "text": "p9", "author_id": "1", "created_at": "2025-01-02T00:00:00Z"}],
         "meta": {"result_count": 1}},
    ])
    client = XClient(FakeHttp(lambda *a: response(next(pages))), "TOKEN", sleep_fn=lambda s: None)
    stats = backfill_x(store, client, "x_btc", ACCOUNTS[:1], ts("2025-01-01 00:00"), ts("2025-02-01 00:00"), max_posts=5)
    assert stats.n_new == 5 and client.posts_read == 5  # stopped at the cap before page 2
    versions = store.versions("x_btc", "0")
    assert versions[0].ingest_mode == "backfill"
    store.close()


def test_x_backfill_resumes_where_it_stopped(tmp_path):
    # Review: a stopped history download had no resume point; running it again read and
    # paid for everything again.
    from qt861.store.news_db import SourceRecord

    store = NewsStore(tmp_path / "n.db")
    store.register_source(SourceRecord("x_btc", "x", "X", "social"), ts("2026-12-01 00:00"))
    calls = []

    def page(ids: list[int], token: str | None) -> dict:
        return {"data": [{"id": str(i), "text": f"p{i}", "author_id": "1", "created_at": "2025-01-01T00:00:00Z"}
                         for i in ids],
                "includes": {"users": [{"id": "1", "username": "saylor"}]},
                "meta": {"result_count": len(ids), "newest_id": str(max(ids)), "oldest_id": str(min(ids)),
                         **({"next_token": token} if token else {})}}

    def handler(url, params, headers):
        calls.append(dict(params))
        if params.get("until_id") == "96":
            return response(page([95, 94], None))
        return response(page([99, 98, 97, 96], "n2"))

    window = (ts("2025-01-01 00:00"), ts("2025-02-01 00:00"))
    client = XClient(FakeHttp(handler), "TOKEN", sleep_fn=lambda s: None)
    backfill_x(store, client, "x_btc", ACCOUNTS[:1], *window, max_posts=4)
    assert client.posts_read == 4 and "end_time" in calls[0]
    # Run again: it asks only for posts below the oldest one stored, without end_time.
    again = XClient(FakeHttp(handler), "TOKEN", sleep_fn=lambda s: None)
    stats = backfill_x(store, again, "x_btc", ACCOUNTS[:1], *window)
    assert calls[1]["until_id"] == "96" and "end_time" not in calls[1] and "start_time" in calls[1]
    assert again.posts_read == 2 and stats.n_new == 2
    # Finished: a third run reads nothing.
    third = XClient(FakeHttp(handler), "TOKEN", sleep_fn=lambda s: None)
    backfill_x(store, third, "x_btc", ACCOUNTS[:1], *window)
    assert third.posts_read == 0 and len(calls) == 2
    store.close()


def test_backfill_cost_estimate_matches_plan():
    est = estimate_backfill_cost(20, ts("2024-12-09 00:00"), ts("2026-12-09 00:00"))
    assert 115_000 < est.expected_posts < 125_000  # plan: 120k posts
    assert 575 < est.expected_cost_usd < 625       # plan: about 600 USD


# --------------------------------------------------------------------- runner


class StubCollector:
    kind = "stub"

    def __init__(self, source, batches):
        self.source = source
        self.batches = list(batches)

    def fetch(self, state):
        from qt861.collect.base import FetchResult
        batch = self.batches.pop(0)
        if isinstance(batch, Exception):
            raise batch
        return FetchResult(batch, self.now(), 200, state=state)

    def possible_gap(self, result, stats, last_ok_at):
        return stats.n_seen > 0 and stats.n_known == 0


def test_runner_bootstrap_gap_and_isolation(tmp_path):
    from qt861.store.news_db import Item
    clock = Clock(ts("2026-12-09 10:00"))
    store = NewsStore(tmp_path / "n.db")
    good = StubCollector(rss_source(), [
        [Item(key="a", title="A"), Item(key="b", title="B")],
        [Item(key="b", title="B"), Item(key="c", title="C")],
        [Item(key="d", title="D")],  # nothing known: the window rolled over
    ])
    good.now = clock
    bad_source = SourceConfig(id="bad", kind="rss", name="Bad", category="media", interval_seconds=300, url="https://bad")
    bad = StubCollector(bad_source, [FetchError("HTTP 503", http_status=503)] * 3)
    bad.now = clock
    runner = Runner(store, [good, bad], now_fn=clock, sleep_fn=lambda s: None, pause_seconds=0)
    out = runner.run_once()
    assert [(o.source_id, o.ok, o.bootstrap) for o in out] == [("feed", True, True), ("bad", False, False)]
    assert store.versions("feed", "a")[0].ingest_mode == "bootstrap"
    clock.advance(minutes=5)
    out = runner.run_once()
    assert out[0].stats.n_new == 1 and not out[0].overflow
    assert store.versions("feed", "c")[0].ingest_mode == "live"
    # bad source backs off: not due again after one interval
    assert [o.source_id for o in out] == ["feed"]
    clock.advance(minutes=5)
    out = runner.run_once()
    assert out[0].overflow
    statuses = build_status(store, [good.source, bad.source], clock.now)
    verdicts = {s.source.id: s.verdict for s in statuses}
    assert verdicts == {"feed": "LEAK", "bad": "NEVER"}
    assert not gate_passed(statuses)
    store.close()


def test_status_gate_passes_after_seven_clean_days(tmp_path):
    from qt861.store.news_db import Item
    clock = Clock(ts("2026-12-01 00:00"))
    store = NewsStore(tmp_path / "n.db")
    source = rss_source()
    counter = iter(range(10_000))

    class Endless(StubCollector):
        def fetch(self, state):
            from qt861.collect.base import FetchResult
            n = next(counter)
            return FetchResult([Item(key=str(n), title=str(n)), Item(key=str(n + 1), title="next")], clock(), 200, state=state)

    collector = Endless(source, [])
    runner = Runner(store, [collector], now_fn=clock, sleep_fn=lambda s: None, pause_seconds=0)
    for _ in range(int(7.2 * 24 * 12)):  # every 5 minutes for 7.2 days
        runner.run_once()
        clock.advance(minutes=5)
    statuses = build_status(store, [source], clock.now)
    assert statuses[0].verdict == "OK", statuses[0]
    assert gate_passed(statuses)
    store.close()
