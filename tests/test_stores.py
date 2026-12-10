from __future__ import annotations

import sqlite3
from datetime import timedelta

import pytest

from qt861.clock import from_iso, to_iso
from qt861.store.news_db import Item, NewsStore, SourceRecord, SourceState
from qt861.store.signals import HorizonSignal, SignalRun, SignalStore
from qt861.textnorm import canonical_url, content_hash, html_to_text

from conftest import ts

# ---------------------------------------------------------------- clock / text


def test_iso_round_trip_is_fixed_width_and_utc():
    t = ts("2026-12-09 10:00").replace(microsecond=123456)
    text = to_iso(t)
    assert text == "2026-12-09T10:00:00.123Z"
    assert from_iso(text) == t.replace(microsecond=123000)
    assert from_iso("2026-12-09T12:00:00+02:00") == ts("2026-12-09 10:00")
    with pytest.raises(ValueError):
        from_iso("2026-12-09T10:00:00")


def test_text_normalisation():
    assert html_to_text("<p>Hello <b>world</b></p><script>x</script>") == "Hello world"
    assert canonical_url("HTTPS://Example.com/a?utm_source=x&id=1#frag") == "https://example.com/a?id=1"
    assert content_hash("A", " b ") == content_hash("A", "b")


# ------------------------------------------------------------------- news db


@pytest.fixture
def news(tmp_path):
    store = NewsStore(tmp_path / "news.db")
    store.register_source(SourceRecord("src", "rss", "Source", "media"), ts("2026-12-01 00:00"))
    yield store
    store.close()


def item(key: str, title: str, text: str = "", published: str | None = None) -> Item:
    return Item(key=key, title=title, text=text, published_at=ts(published) if published else None)


def test_versions_and_append_only(news):
    t0 = ts("2026-12-09 10:00")
    stats = news.record_items("src", [item("a", "A"), item("b", "B")], seen_at=t0, ingest_mode="bootstrap")
    assert (stats.n_new, stats.n_changed) == (2, 0)
    stats = news.record_items("src", [item("a", "A"), item("b", "B2")], seen_at=t0 + timedelta(minutes=5), ingest_mode="live")
    assert (stats.n_new, stats.n_changed, stats.n_unchanged) == (0, 1, 1)
    # A -> B -> A gives a third version (only the latest version is compared).
    news.record_items("src", [item("b", "B")], seen_at=t0 + timedelta(minutes=10), ingest_mode="live")
    assert [v.version_no for v in news.versions("src", "b")] == [1, 2, 3]
    assert news.count_items() == 2
    with pytest.raises(sqlite3.DatabaseError):
        news._conn.execute("UPDATE raw_items SET title = 'x'")
    with pytest.raises(sqlite3.DatabaseError):
        news._conn.execute("DELETE FROM raw_items")


def test_items_as_of_uses_first_seen_and_backfill_delay(news):
    news.record_items("src", [item("live", "L", published="2026-12-09 08:00")], seen_at=ts("2026-12-09 10:00"), ingest_mode="live")
    news.record_items("src", [item("old", "O", published="2026-12-09 09:00")], seen_at=ts("2026-12-10 00:00"), ingest_mode="backfill")
    news.record_items("src", [item("nopub", "N")], seen_at=ts("2026-12-10 00:00"), ingest_mode="backfill")

    def keys(as_of, since=None):
        return [v.item_key for v in news.items_as_of(ts(as_of), since=ts(since) if since else None)]

    # Backfill counts from published + 15 min; without a publication time never.
    assert keys("2026-12-09 09:14") == []
    assert keys("2026-12-09 09:15") == ["old"]
    # Live items count from first_seen, not from their (earlier) publication time.
    assert keys("2026-12-09 09:59") == ["old"]
    assert keys("2026-12-09 10:00") == ["old", "live"]
    assert keys("2026-12-09 10:00", since="2026-12-09 09:15") == ["live"]
    assert keys("2026-12-09 10:00", since="2026-12-09 09:14") == ["old", "live"]
    # available_at is reported
    got = news.items_as_of(ts("2026-12-09 12:00"))
    assert {v.item_key: v.available_at for v in got} == {
        "old": ts("2026-12-09 09:15"),
        "live": ts("2026-12-09 10:00"),
    }


def test_items_as_of_returns_newest_visible_version(news):
    news.record_items("src", [item("a", "v1")], seen_at=ts("2026-12-09 10:00"), ingest_mode="live")
    news.record_items("src", [item("a", "v2")], seen_at=ts("2026-12-09 11:00"), ingest_mode="live")
    assert [v.title for v in news.items_as_of(ts("2026-12-09 10:30"))] == ["v1"]
    assert [v.title for v in news.items_as_of(ts("2026-12-09 11:30"))] == ["v2"]
    # The edit is news in its window; the original is not repeated.
    window = news.items_as_of(ts("2026-12-09 11:30"), since=ts("2026-12-09 10:30"))
    assert [(v.title, v.version_no) for v in window] == [("v2", 2)]


def test_repeat_inside_one_fetch_is_not_evidence_of_overlap(news):
    # A paged list shifted by a new flash shows one entry twice in the same fetch.
    stats = news.record_items("src", [item("1101", "a"), item("1100", "b"), item("1100", "b")],
                              seen_at=ts("2026-12-09 10:00"), ingest_mode="live")
    assert (stats.n_new, stats.n_duplicate, stats.n_known) == (2, 1, 0)
    assert news.count_items() == 2


def test_versions_in_window_keeps_every_version(news):
    """History extraction must see the first version too: decisions between the two edits used it."""
    news.record_items("src", [item("a", "v1")], seen_at=ts("2026-12-09 10:00"), ingest_mode="live")
    news.record_items("src", [item("a", "v2")], seen_at=ts("2026-12-09 14:00"), ingest_mode="live")
    news.record_items("src", [item("old", "O", published="2026-12-09 11:00")], seen_at=ts("2026-12-10 00:00"),
                      ingest_mode="backfill")
    window = news.versions_in_window(ts("2026-12-09 09:00"), ts("2026-12-09 23:00"))
    assert [(v.item_key, v.version_no, v.available_at) for v in window] == [
        ("a", 1, ts("2026-12-09 10:00")), ("old", 1, ts("2026-12-09 11:15")), ("a", 2, ts("2026-12-09 14:00"))]
    # (start, end]: a version visible exactly at the start belongs to the window before.
    later = news.versions_in_window(ts("2026-12-09 10:00"), ts("2026-12-09 14:00"))
    assert [(v.item_key, v.version_no) for v in later] == [("old", 1), ("a", 2)]


def test_backfill_never_adds_versions_to_known_items(news):
    news.record_items("src", [item("a", "live text")], seen_at=ts("2026-12-09 10:00"), ingest_mode="live")
    stats = news.record_items("src", [item("a", "edited", published="2026-12-09 09:00")], seen_at=ts("2026-12-10 00:00"), ingest_mode="backfill")
    assert stats.n_changed == 0
    assert len(news.versions("src", "a")) == 1


def test_source_state_cursor_round_trip(news):
    now = ts("2026-12-09 10:00")
    assert news.get_state("src") == SourceState()
    news.set_state("src", SourceState(etag='"e1"', cursor={"since_id": {"q": "123"}}), now)
    state = news.get_state("src")
    assert state.etag == '"e1"' and state.cursor == {"since_id": {"q": "123"}}


def test_versions_after_walks_insertion_order(news):
    news.record_items("src", [item("a", "A"), item("b", "B")], seen_at=ts("2026-12-09 10:00"), ingest_mode="live")
    first = news.versions_after(0, limit=1)
    assert [v.item_key for v in first] == ["a"]
    rest = news.versions_after(first[-1].item_version_id)
    assert [v.item_key for v in rest] == ["b"]
    assert news.max_version_id() == rest[-1].item_version_id


# ------------------------------------------------------------------- signals


def run(as_of="2026-12-09 12:00", kind="rolling", mode="live", score=0.3, **kw) -> SignalRun:
    as_of_dt = ts(as_of)
    return SignalRun(
        as_of=as_of_dt,
        instrument="BTC",
        kind=kind,
        mode=mode,
        model_id="claude-opus-5-5",
        prompt_version="synth@1",
        valid_until=as_of_dt + timedelta(hours=8),
        signals=[HorizonSignal("1d", score, 0.6), HorizonSignal("1w", 0.1, 0.5)],
        max_input_seen_at=kw.pop("max_input_seen_at", as_of_dt - timedelta(minutes=1)),
        event_risk=0.2,
        regime="narrative",
        **kw,
    )


def test_signal_store_validates_and_freezes(tmp_path):
    store = SignalStore(tmp_path / "signals.db")
    now = ts("2026-12-09 12:05")
    run_id = store.write_run(run(), now=now)
    rows = store.rows(instrument="BTC")
    assert [(r.horizon, r.score, r.kind) for r in rows] == [("1d", 0.3, "rolling"), ("1w", 0.1, "rolling")]
    with pytest.raises(sqlite3.IntegrityError):
        store.write_run(run(), now=now)  # same identity twice
    with pytest.raises(sqlite3.DatabaseError):
        store._conn.execute("UPDATE signals SET score = 0")
    # look-ahead input
    with pytest.raises(ValueError, match="look-ahead"):
        store.write_run(run(as_of="2026-12-09 16:00", max_input_seen_at=ts("2026-12-09 16:01")), now=ts("2026-12-09 16:05"))
    # out of range
    with pytest.raises(ValueError):
        store.write_run(run(as_of="2026-12-09 20:00", score=1.5), now=ts("2026-12-09 20:01"))
    # a "live" row written long after its decision time is a replay
    with pytest.raises(ValueError, match="replay"):
        store.write_run(run(as_of="2026-12-08 00:00"), now=now)
    store.write_run(run(as_of="2026-12-08 00:00", mode="replay"), now=now)
    latest = store.latest_live("BTC", now=now)
    assert {r.run_id for r in latest} == {run_id}
    assert store.latest_live("BTC", now=now, kind="daily") == []
    store.close()


def test_signal_csv_export(tmp_path):
    store = SignalStore(tmp_path / "signals.db")
    store.write_run(run(), now=ts("2026-12-09 12:05"))
    target = tmp_path / "out" / "signal_table.csv"
    assert store.export_csv(target) == 2
    lines = target.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("as_of,instrument,kind,horizon,score,conviction")
    assert lines[1].startswith("2026-12-09T12:00:00.000Z,BTC,rolling,1d,0.3,0.6")
    store.close()
