from __future__ import annotations

import json
import sqlite3

import pytest

from qt861.clock import to_iso
from qt861.store.research_db import ResearchStore, StateVersion, ThreadVersion

from conftest import ts


@pytest.fixture
def research(tmp_path):
    store = ResearchStore(tmp_path / "research.db")
    yield store
    store.close()


def _extraction(version_id: int, **overrides) -> dict:
    row = {
        "item_version_id": version_id, "model": "m", "prompt_version": "p1", "source_id": "src",
        "item_key": f"k{version_id}", "available_at": to_iso(ts("2026-12-09 10:00")),
        "created_at": to_iso(ts("2026-12-09 10:01")), "relevant": 1,
        "instruments": json.dumps(["BTC"]), "event_type": "etf_flow", "direction": 0.4,
        "strength": 0.6, "horizon": "days", "claim_type": "fact", "credibility": 0.8,
        "summary": "s", "entities": json.dumps(["BlackRock"]), "thread_hints": json.dumps([]),
        "raw_json": "{}",
    }
    row.update(overrides)
    return row


def _thread(key: str, version: int, as_of: str, stance: float = 0.1) -> ThreadVersion:
    return ThreadVersion(
        thread_key=key, version=version, as_of=ts(as_of), scope="BTC", title=key,
        status="active", summary=f"{key} v{version}", stance=stance, weight=0.5, heat=0.3,
        timeline=[{"at": as_of, "what": "x"}], catalysts=[], changed_by="test",
    )


def test_extractions_are_idempotent_and_frozen(research):
    research.save_extraction(_extraction(1))
    research.save_extraction(_extraction(1, summary="other"))  # ignored, not replaced
    research.save_extraction(_extraction(2))
    assert research.extracted_ids([1, 2, 3], "m", "p1") == {1, 2}
    assert research.extracted_ids([1, 2], "m", "p2") == set()
    found = research.extractions_for([1, 2], "m", "p1")
    assert found[1]["summary"] == "s"
    assert found[1]["instruments"] == ["BTC"] and found[1]["entities"] == ["BlackRock"]
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        research._conn.execute("UPDATE extractions SET summary = 'x'")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        research._conn.execute("DELETE FROM extractions")


def test_llm_calls_and_spend(research):
    base = dict(
        created_at=to_iso(ts("2026-12-09 10:00")), run_label="live", purpose="extract",
        model="claude-haiku-5-5", served_model="claude-haiku-5-5", prompt_version="p1",
        request_hash="h", input_tokens=1000, output_tokens=200, cost_usd=0.0002, ok=1,
    )
    research.log_call(**base)
    research.log_call(**base)
    research.log_call(**{**base, "ok": 0, "cost_usd": None, "error": "connection reset"})
    # A reply that failed validation was billed all the same: it counts towards the cap.
    research.log_call(**{**base, "ok": 0, "cost_usd": 0.0003, "error": "bad JSON"})
    research.log_call(**{**base, "run_label": "replay-a", "cost_usd": 1.0})
    spend = research.spend(run_label="live")
    assert spend["extract:claude-haiku-5-5"]["n"] == 4
    assert spend["extract:claude-haiku-5-5"]["n_ok"] == 2
    assert spend["extract:claude-haiku-5-5"]["cost"] == pytest.approx(0.0007)
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        research._conn.execute("DELETE FROM llm_calls")


def test_events_upsert_and_window(research):
    event = {
        "event_id": "e1", "instrument": "BTC",
        "first_available_at": to_iso(ts("2026-12-09 10:00")),
        "last_available_at": to_iso(ts("2026-12-09 10:30")), "title": "ETF inflow",
        "event_type": "etf_flow", "n_items": 2, "n_sources": 2, "direction": 0.5,
        "strength": 0.5, "novelty": 0.8, "thread_key": None,
        "members_json": json.dumps([1, 2]), "updated_at": to_iso(ts("2026-12-09 10:30")),
    }
    research.upsert_event("live", event)
    research.set_event_thread("live", "e1", "etf_flows")
    research.upsert_event("live", {**event, "n_items": 3, "members_json": json.dumps([1, 2, 3]),
                                   "last_available_at": to_iso(ts("2026-12-09 12:00"))})
    found = research.events_between("live", "BTC", ts("2026-12-09 11:00"), ts("2026-12-09 13:00"))
    assert len(found) == 1
    assert found[0]["n_items"] == 3 and found[0]["members"] == [1, 2, 3]
    assert found[0]["thread_key"] == "etf_flows"  # kept when the update carries no thread
    assert research.events_between("live", "BTC", ts("2026-12-09 12:00"), ts("2026-12-09 13:00")) == []
    assert research.events_between("replay", "BTC", ts("2026-12-09 00:00"), ts("2026-12-10 00:00")) == []


def test_threads_and_state_are_point_in_time_and_namespaced(research):
    now = ts("2026-12-09 20:00")
    research.save_thread("live", _thread("rates_path", 1, "2026-12-09 04:00", 0.1), now)
    research.save_thread("live", _thread("rates_path", 2, "2026-12-09 08:00", -0.2), now)
    research.save_thread("live", _thread("etf_flows", 1, "2026-12-09 08:00", 0.3), now)
    research.save_thread("replay", _thread("rates_path", 1, "2026-12-09 00:00", 0.9), now)

    at_six = research.threads_as_of("live", ts("2026-12-09 06:00"))
    assert set(at_six) == {"rates_path"} and at_six["rates_path"].version == 1
    at_nine = research.threads_as_of("live", ts("2026-12-09 09:00"))
    assert at_nine["rates_path"].stance == -0.2 and at_nine["etf_flows"].version == 1
    assert research.threads_as_of("replay", ts("2026-12-09 09:00"))["rates_path"].stance == 0.9
    # Version numbers are assigned on save, so two writers holding the same old version
    # (a live cycle and a check run, say) cannot collide.
    saved = research.save_thread("live", _thread("rates_path", 2, "2026-12-09 09:00"), now)
    assert saved.version == 3
    assert research.threads_as_of("live", ts("2026-12-09 10:00"))["rates_path"].version == 3
    # A replay re-running an earlier decision writes an older-dated version: reads still
    # pick the version by date first.
    research.save_thread("live", _thread("rates_path", 1, "2026-12-09 05:00", 0.7), now)
    assert research.threads_as_of("live", ts("2026-12-09 06:00"))["rates_path"].stance == 0.7
    assert research.threads_as_of("live", ts("2026-12-09 10:00"))["rates_path"].version == 3

    for version, hour in ((1, "04:00"), (2, "08:00")):
        research.save_state(
            "live",
            StateVersion("BTC", version, ts(f"2026-12-09 {hour}"), {"v": version}, [], "test"),
            now,
        )
    assert research.state_as_of("live", "BTC", ts("2026-12-09 03:00")) is None
    assert research.state_as_of("live", "BTC", ts("2026-12-09 05:00")).state == {"v": 1}
    assert research.state_as_of("live", "BTC", ts("2026-12-09 23:00")).version == 2
    history = research.state_history("live", "BTC", ts("2026-12-09 00:00"), ts("2026-12-10 00:00"))
    assert [s.version for s in history] == [1, 2]


def test_synth_runs_and_cursors(research):
    record = {
        "run_id": "r1", "run_label": "live", "instrument": "BTC", "kind": "rolling",
        "as_of": to_iso(ts("2026-12-09 08:00")), "created_at": to_iso(ts("2026-12-09 08:01")),
        "model": "claude-opus-5-5", "prompt_version": "s1", "status": "ok", "error": None,
        "signal_run_id": "sig1", "input_json": "{}", "output_json": "{}",
    }
    research.save_synth_run(record)
    research.save_synth_run({**record, "run_id": "r2", "as_of": to_iso(ts("2026-12-09 12:00")),
                             "status": "failed", "error": "x"})
    assert research.last_synth("live", "BTC", "rolling")["run_id"] == "r1"
    assert len(research.synth_runs("live", "BTC", ts("2026-12-09 00:00"), ts("2026-12-10 00:00"))) == 2
    assert research.get_cursor("extract:m:p1") is None
    research.set_cursor("extract:m:p1", "41", ts("2026-12-09 08:00"))
    research.set_cursor("extract:m:p1", "42", ts("2026-12-09 09:00"))
    assert research.get_cursor("extract:m:p1") == "42"


def test_reopen_checks_schema_version(tmp_path):
    path = tmp_path / "r.db"
    ResearchStore(path).close()
    ResearchStore(path).close()
    conn = sqlite3.connect(path)
    conn.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()
    with pytest.raises(RuntimeError):
        ResearchStore(path)
