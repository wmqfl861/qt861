"""The AI pipeline with a fake model: request shapes, costs, extraction, events, threads,
synthesis, the code signal, and full live cycles with the time discipline checked."""

from __future__ import annotations

import csv
import itertools
import json
import re
import sqlite3
from datetime import timedelta
from types import SimpleNamespace as NS

import pytest

from qt861 import cli
from qt861.ai.aggregate import attention_z, bottom_up
from qt861.ai.cluster import Clusterer, Event, Member, event_as_of
from qt861.ai.extract import Extractor
from qt861.ai.llm import LLMClient, LLMError, LLMRefusal, LLMRequest
from qt861.ai.models import clean_after, model_info
from qt861.ai.pipeline import ModelPlan, Pipeline
from qt861.ai.synth import apply_updates, median_signals
from qt861.ai.threads import ThreadKeeper
from qt861.clock import from_iso, to_iso
from qt861.config import REPO_ROOT, Paths, Settings, load_instruments, load_settings
from qt861.store.news_db import Item, NewsStore, SourceRecord
from qt861.store.research_db import ResearchStore
from qt861.store.signals import SignalStore

from conftest import Clock, ts

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["x"], "properties": {"x": {"type": "number"}}}


# --------------------------------------------------------------------- fakes


def message(data, *, model="claude-opus-5-5", stop="end_turn", inp=2000, out=500, cache_read=0,
            cache_write=0, iterations=None):
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    return NS(id="msg_test", model=model, stop_reason=stop, content=[NS(type="text", text=text)],
              usage=NS(input_tokens=inp, output_tokens=out, cache_read_input_tokens=cache_read,
                       cache_creation_input_tokens=cache_write, iterations=iterations))


class FakeTransport:
    """Answers like the API: ``answer(params)`` returns a message (or raises)."""

    def __init__(self, answer):
        self.answer = answer
        self.sent: list[tuple[dict, bool]] = []
        self.batches: dict[str, list] = {}

    def send(self, params, *, fallbacks):
        self.sent.append((params, fallbacks))
        return self.answer(params)

    def submit_batch(self, requests):
        batch_id = f"batch{len(self.batches) + 1}"
        self.batches[batch_id] = requests
        return batch_id

    def batch_status(self, batch_id):
        return "ended"

    def batch_results(self, batch_id):
        for custom_id, params in self.batches[batch_id]:
            yield custom_id, self.answer(params), None

    def purposes(self) -> list[str]:
        return [purpose_of(p) for p, _ in self.sent]


def purpose_of(params) -> str:
    props = params["output_config"]["format"]["schema"]["properties"]
    for key, name in (("relevant", "extract"), ("assignments", "threads"), ("section_updates", "synth"),
                      ("divergences", "rebuild"), ("x", "test")):
        if key in props:
            return name
    return "sample"


def user_text(params) -> str:
    return "\n".join(block["text"] for block in params["messages"][0]["content"])


# ------------------------------------------------------------ request shapes


def _request(model, **kw):
    return LLMRequest(purpose="t", model=model, prompt_version="v1", system="sys", user="hello",
                      schema=SCHEMA, **kw)


def test_request_params_follow_each_model():
    opus = _request("claude-opus-5-5", effort="high", max_tokens=32000).params()
    assert "thinking" not in opus  # always on, the parameter is omitted
    assert opus["output_config"] == {"format": {"type": "json_schema", "schema": SCHEMA}, "effort": "high"}
    assert opus["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in opus

    haiku = _request("claude-haiku-5-5", effort="low", thinking_off=True).params()
    assert haiku["thinking"] == {"type": "disabled"}
    # Thinking cannot be switched off above effort high on Haiku 5.5.
    assert "thinking" not in _request("claude-haiku-5-5", effort="max", thinking_off=True).params()

    old = _request("claude-opus-4-6", effort="high").params()
    assert old["thinking"] == {"type": "adaptive"}
    haiku45 = _request("claude-haiku-4-5", effort="low").params()
    assert "effort" not in haiku45["output_config"] and "thinking" not in haiku45
    assert clean_after("claude-haiku-4-5", "claude-opus-4-6").isoformat() == "2025-08-31"


def test_call_logs_cost_and_parses(tmp_path):
    research = ResearchStore(tmp_path / "r.db")
    transport = FakeTransport(lambda p: message({"x": 1}, inp=1000, out=100, cache_read=5000, cache_write=2000))
    llm = LLMClient(research, run_label="live", transport=transport, allow_fallbacks=True)
    result = llm.call(_request("claude-opus-5-5", effort="high"))
    assert result.data == {"x": 1}
    expected = (1000 * 4 + 100 * 20 + 5000 * 0.2 + 2000 * 4 * 1.25) / 1e6
    assert result.cost_usd == pytest.approx(expected)
    assert transport.sent[0][1] is True  # fallbacks requested for Opus 5.5 in a live client
    spend = research.spend(run_label="live")
    assert spend["t:claude-opus-5-5"]["cost"] == pytest.approx(expected)

    # Haiku 5.5 has no server-side fallback: never requested, even in a live client.
    transport.answer = lambda p: message({"x": 2}, model="claude-haiku-5-5")
    llm.call(_request("claude-haiku-5-5"))
    assert transport.sent[1][1] is False


def test_refusal_cutoff_and_bad_json_are_errors(tmp_path):
    research = ResearchStore(tmp_path / "r.db")
    answers = iter([message("", stop="refusal"), message('{"x": 1', stop="max_tokens"), message("not json")])
    llm = LLMClient(research, run_label="live", transport=FakeTransport(lambda p: next(answers)))
    with pytest.raises(LLMRefusal):
        llm.call(_request("claude-opus-5-5"))
    with pytest.raises(LLMError, match="max_tokens"):
        llm.call(_request("claude-opus-5-5"))
    with pytest.raises(LLMError, match="not JSON"):
        llm.call(_request("claude-opus-5-5"))
    with sqlite3.connect(tmp_path / "r.db") as conn:
        rows = conn.execute("SELECT ok, error FROM llm_calls ORDER BY call_id").fetchall()
    assert [r[0] for r in rows] == [0, 0, 0]
    assert rows[0][1] == "refusal" and rows[1][1] == "max_tokens"


def test_fallback_attempts_bill_at_each_models_rates(tmp_path):
    research = ResearchStore(tmp_path / "r.db")
    iterations = [
        NS(type="message", model="claude-opus-5-5", input_tokens=3000, output_tokens=0,
           cache_read_input_tokens=0, cache_creation_input_tokens=0),
        NS(type="fallback_message", model="claude-opus-4-8", input_tokens=3000, output_tokens=400,
           cache_read_input_tokens=0, cache_creation_input_tokens=0),
    ]
    transport = FakeTransport(lambda p: message({"x": 1}, model="claude-opus-4-8", iterations=iterations))
    llm = LLMClient(research, run_label="live", transport=transport, allow_fallbacks=True)
    result = llm.call(_request("claude-opus-5-5"))
    assert result.fallback_used and result.served_model == "claude-opus-4-8"
    assert result.cost_usd == pytest.approx((3000 * 4 + 3000 * 5 + 400 * 25) / 1e6)


def test_budget_stops_calls(tmp_path):
    research = ResearchStore(tmp_path / "r.db")
    llm = LLMClient(research, run_label="r", transport=FakeTransport(lambda p: message({"x": 1})), budget_usd=0.001)
    llm.call(_request("claude-opus-5-5"))
    with pytest.raises(LLMError, match="budget"):
        llm.call(_request("claude-opus-5-5"))


# ------------------------------------------------------------- news fixtures

EXTRACT = {
    "Spot bitcoin ETF inflows hit a record": dict(
        event_type="etf_flows", claim_type="fact", direction=0.6, strength=0.7, credibility=0.8, horizon="days",
        entities=["BlackRock", "IBIT"], event_key="spot bitcoin etf record inflows", summary="现货比特币 ETF 单日净流入创纪录"),
    "Record ETF inflows continue for bitcoin funds": dict(
        event_type="etf_flows", claim_type="fact", direction=0.5, strength=0.6, credibility=0.7, horizon="days",
        entities=["BlackRock"], event_key="spot bitcoin etf record inflows", summary="比特币 ETF 资金继续流入"),
    "Federal Reserve holds rates steady": dict(
        event_type="monetary_policy", claim_type="official", direction=-0.1, strength=0.5, credibility=1.0,
        horizon="weeks", entities=["Federal Reserve"], event_key="fed holds rates december", summary="美联储维持利率不变"),
    "Exchange hack drains hot wallet": dict(
        event_type="security_incident", claim_type="fact", direction=-0.7, strength=0.6, credibility=0.7,
        horizon="intraday", entities=["ExampleEx"], event_key="exchange hot wallet hack", summary="某交易所热钱包被盗"),
    "Late news after the decision": dict(
        event_type="etf_flows", claim_type="fact", direction=0.9, strength=0.9, credibility=0.9, horizon="days",
        entities=["Late"], event_key="late story", summary="决策之后才出现的新闻"),
}


def extract_answer(params) -> dict:
    title = re.search(r"^Title: (.*)$", user_text(params), re.M).group(1)
    if "boom" in title:
        raise RuntimeError("connection reset")
    if "forbidden" in title:
        return message("", stop="refusal", model=params["model"])
    fields = EXTRACT.get(title)
    if fields is None:
        data = dict(relevant=False, instruments=[], event_type="other", claim_type="opinion", direction=0,
                    strength=0, credibility=0.5, horizon="days", novelty_hint="new", entities=[], event_key="",
                    catalyst=None, summary="")
    else:
        data = dict(relevant=True, instruments=["BTC"], novelty_hint="new", catalyst=None, **fields)
    return message(data, model=params["model"], inp=800, out=150)


def _item(key, title, *, url=True, text="", published=None):
    return Item(key=key, title=title, text=text, url=f"https://news.example/{key}" if url else None,
                published_at=published)


@pytest.fixture
def instruments():
    return load_instruments(REPO_ROOT / "config")


@pytest.fixture
def news(tmp_path):
    store = NewsStore(tmp_path / "data" / "news" / "news.db")
    t0 = ts("2026-12-01 00:00")
    store.register_source(SourceRecord("coindesk", "rss", "CoinDesk", "media"), t0)
    store.register_source(SourceRecord("theblock", "rss", "The Block", "media"), t0)
    store.register_source(SourceRecord("fed_press", "rss", "Federal Reserve", "official"), t0)
    store.record_items("coindesk", [_item("a1", "Spot bitcoin ETF inflows hit a record")],
                       seen_at=ts("2026-12-05 12:00"), ingest_mode="live")
    store.record_items("theblock", [_item("b1", "Record ETF inflows continue for bitcoin funds")],
                       seen_at=ts("2026-12-05 13:00"), ingest_mode="live")
    store.record_items("fed_press", [_item("f1", "Federal Reserve holds rates steady"),
                                     _item("f2", "Board announces new committee members", text="Two members were named.")],
                       seen_at=ts("2026-12-05 18:00"), ingest_mode="live")
    store.record_items("coindesk", [_item("a3", "Exchange hack drains hot wallet")],
                       seen_at=ts("2026-12-05 19:00"), ingest_mode="live")
    store.record_items("coindesk", [_item("late", "Late news after the decision")],
                       seen_at=ts("2026-12-05 21:00"), ingest_mode="live")
    yield store
    store.close()


# ---------------------------------------------------------------- extraction


def test_extraction_routes_by_keywords_and_resumes_after_failures(tmp_path, news, instruments):
    research = ResearchStore(tmp_path / "r.db")
    clock = Clock(ts("2026-12-05 21:05"))
    news.record_items("coindesk", [_item("x1", "bitcoin boom headline"), _item("x2", "forbidden bitcoin text")],
                      seen_at=ts("2026-12-05 21:01"), ingest_mode="live")
    transport = FakeTransport(extract_answer)
    llm = LLMClient(research, run_label="live", transport=transport, now=clock)
    extractor = Extractor(news, research, llm, list(instruments.values()), model="claude-haiku-5-5", workers=2, now=clock)
    stats = extractor.run_pending()
    assert stats.skipped_by_keywords == 1  # the Fed item without a keyword
    assert stats.extracted == 5 and stats.relevant == 5
    assert stats.refused == 1 and stats.failed == 1
    # Every request switched Haiku 5.5's thinking off and asked for low effort.
    params = transport.sent[0][0]
    assert params["thinking"] == {"type": "disabled"} and params["output_config"]["effort"] == "low"
    # The cursor stops before the failed item, so the next run retries it.
    failed_id = max(v.item_version_id for v in news.versions_after(0)) - 1
    assert int(research.get_cursor(extractor.cursor_name)) == failed_id - 1
    transport.answer = lambda p: extract_answer(p) if "boom" not in user_text(p) else message(
        dict(relevant=False, instruments=[], event_type="other", claim_type="opinion", direction=0, strength=0,
             credibility=0.5, horizon="days", novelty_hint="new", entities=[], event_key="", catalyst=None,
             summary=""), model=p["model"])
    again = extractor.run_pending()
    assert again.extracted == 1 and again.already_done >= 1 and again.failed == 0
    rows = research.extractions_for([v.item_version_id for v in news.versions_after(0)], "claude-haiku-5-5",
                                    extractor.prompt_version)
    a1 = next(r for r in rows.values() if r["item_key"] == "a1")
    assert a1["available_at"] == to_iso(ts("2026-12-05 12:00")) and a1["instruments"] == ["BTC"]
    assert next(r for r in rows.values() if r["item_key"] == "x2")["relevant"] == 0  # declined


def test_history_window_uses_one_half_price_batch(tmp_path, news, instruments):
    research = ResearchStore(tmp_path / "r.db")
    clock = Clock(ts("2026-12-07 00:00"))
    transport = FakeTransport(extract_answer)
    llm = LLMClient(research, run_label="history", transport=transport, now=clock)
    extractor = Extractor(news, research, llm, list(instruments.values()), model="claude-haiku-4-5",
                          effort=None, thinking_off=False, now=clock)
    stats = extractor.run_window(ts("2026-12-05 00:00"), ts("2026-12-05 20:00"), sleep=lambda s: None)
    assert stats.batch_id == "batch1" and len(transport.batches["batch1"]) == 4
    assert stats.extracted == 4 and not transport.sent  # nothing went through the per-call path
    expected = 4 * (800 * 1 + 150 * 5) / 1e6 * 0.5
    assert stats.cost_usd == pytest.approx(expected)
    # Run again: everything is done, nothing is submitted.
    assert extractor.run_window(ts("2026-12-05 00:00"), ts("2026-12-05 20:00")).already_done == 4
    assert len(transport.batches) == 1


# -------------------------------------------------------------------- events


def _member(i, at, key, src="s1", direction=0.5, ik=None, **kw):
    return {"item_version_id": i, "available_at": to_iso(ts(at)), "source_id": src, "item_key": ik or f"k{i}",
            "direction": direction, "strength": kw.get("strength", 0.6), "credibility": kw.get("credibility", 0.8),
            "horizon": kw.get("horizon", "days"), "claim_type": "fact", "entities": kw.get("entities", ["IBIT"]),
            "summary": f"summary {i}", "event_type": kw.get("event_type", "etf_flows"),
            "raw_json": json.dumps({"event_key": key, "novelty_hint": kw.get("hint", "new")})}


def test_clustering_merges_reports_and_rebuilds_past_views(tmp_path):
    research = ResearchStore(tmp_path / "r.db")
    clusterer = Clusterer(research, "live")
    now = ts("2026-12-05 12:00")
    rows = [
        _member(1, "2026-12-05 10:00", "spot etf record inflows", src="coindesk"),
        _member(2, "2026-12-05 11:00", "record etf inflows spot", src="theblock"),
        _member(3, "2026-12-05 11:30", "exchange hack", src="coindesk", direction=-0.7, event_type="security_incident",
                entities=["ExampleEx"]),
    ]
    clusterer.add("BTC", rows, {"coindesk": "media", "theblock": "media"}, now)
    events = clusterer.events_as_of("BTC", ts("2026-12-05 00:00"), now)
    assert len(events) == 2
    etf = next(e for e in events if e.event_type == "etf_flows")
    assert etf.summary()["n_sources"] == 2
    # The same event as it looked at 10:30 had one report.
    assert len(event_as_of(etf, ts("2026-12-05 10:30")).members) == 1
    # Re-adding the same rows (the overlap of the next pass) changes nothing.
    clusterer.add("BTC", rows, {"coindesk": "media", "theblock": "media"}, now)
    assert len(clusterer.events_as_of("BTC", ts("2026-12-05 00:00"), now)) == 2
    # An edited article (same source and key, new version) replaces its old version.
    edited = _member(4, "2026-12-05 12:30", "spot etf record inflows", src="coindesk", ik="k1", direction=0.9)
    clusterer.add("BTC", [edited], {"coindesk": "media"}, now)
    etf = next(e for e in clusterer.events_as_of("BTC", ts("2026-12-05 00:00"), ts("2026-12-05 13:00"))
               if e.event_type == "etf_flows")
    assert sorted(m.id for m in etf.current()) == [2, 4]
    # A repeat of an old story a week later starts a new event with low novelty.
    repeat = _member(5, "2026-12-09 10:00", "exchange hack", src="coindesk", event_type="security_incident",
                     entities=["ExampleEx"])
    clusterer.add("BTC", [repeat], {"coindesk": "media"}, ts("2026-12-09 10:00"))
    late = clusterer.events_as_of("BTC", ts("2026-12-09 00:00"), ts("2026-12-09 11:00"))
    assert len(late) == 1 and late[0].novelty <= 0.3


def _event(i, at, direction, *, sources=1, horizon="days", novelty=1.0):
    members = [Member(id=i * 10 + k, at=to_iso(ts(at)), src=f"s{k}", cat="media", dir=direction, strength=0.8,
                      cred=0.8, hz=horizon, claim="fact", key="k", ents=[], summary="x", ik=f"s{k}/{i}")
               for k in range(sources)]
    return Event(f"e{i}", "BTC", "etf_flows", members, novelty=novelty)


def test_bottom_up_scores_and_decay():
    as_of = ts("2026-12-05 12:00")
    bullish = bottom_up([_event(1, "2026-12-05 10:00", 0.8, sources=3)], as_of)
    assert bullish["1d"]["score"] > 0.3 and bullish["1d"]["conviction"] > 0.2 and bullish["events_used"] == 1
    mixed = bottom_up([_event(1, "2026-12-05 10:00", 0.8), _event(2, "2026-12-05 10:00", -0.8)], as_of)
    assert abs(mixed["1d"]["score"]) < 1e-9 and mixed["1d"]["conviction"] == 0
    stale = bottom_up([_event(1, "2026-10-01 10:00", 0.8, horizon="intraday")], as_of)
    assert stale["events_used"] == 0 and stale["1d"]["score"] == 0
    # Month-horizon news weighs on the 1-month signal, not the 1-day one.
    slow = bottom_up([_event(1, "2026-12-05 10:00", 0.8, horizon="months")], as_of)
    assert slow["1m"]["score"] > slow["1d"]["score"]


def test_attention_needs_history_and_detects_spikes():
    as_of = ts("2026-12-20 12:00")
    quiet = [_event(i, f"2026-12-{d:02d} 08:00", 0.1) for i, d in enumerate(range(1, 20))]
    assert attention_z(quiet[-3:], as_of) is None  # not enough history
    spike = quiet + [_event(100 + k, "2026-12-20 09:00", 0.1) for k in range(12)]
    assert attention_z(spike, as_of) > 3
    assert abs(attention_z(quiet + [_event(99, "2026-12-20 09:00", 0.1)], as_of)) < 1


# ----------------------------------------------------------- threads, synth


def test_median_signals_and_state_updates():
    samples = [
        {"bias_1d": 0.3, "bias_1w": 0.2, "bias_1m": 0.1, "conviction_1d": 0.5, "regime": "narrative", "event_risk": 2},
        {"bias_1d": 0.1, "bias_1w": 0.4, "bias_1m": 0.1, "conviction_1d": 0.7, "regime": "leverage", "event_risk": 0.2},
        {"bias_1d": 0.5, "bias_1w": 0.3, "bias_1m": -0.1, "conviction_1d": 0.6, "regime": "narrative"},
    ]
    signals = median_signals(samples)
    assert signals["bias_1d"] == 0.3 and signals["bias_1d_spread"] == pytest.approx(0.4)
    assert signals["regime"] == "narrative"
    assert signals["event_risk"] == pytest.approx(0.6)  # 2 is clamped to 1 before the median
    state, changelog = apply_updates({"summary": "old"}, [
        {"section": "summary", "new_text": "new", "reason": "r", "evidence_event_ids": ["e1"]},
        {"section": "not_a_section", "new_text": "x"},
        {"section": "macro", "new_text": ""},
    ])
    assert state["summary"] == "new" and state["macro"] == "" and len(changelog) == 1


def test_threads_seed_assign_open_and_cool(tmp_path, instruments):
    research = ResearchStore(tmp_path / "r.db")
    btc = instruments["BTC"]
    keeper = ThreadKeeper(research, None, "live", model="claude-opus-5-5", now=lambda: ts("2026-12-05 12:00"))
    assert keeper.seed(ts("2026-12-01 00:00"), btc.thread_seeds) == len(btc.thread_seeds)
    assert keeper.seed(ts("2026-12-01 00:00"), btc.thread_seeds) == 0  # once only

    def answer(params):
        payload = json.loads(user_text(params))
        events = [e["event_id"] for e in payload["new_events"]]
        return message({
            "assignments": [{"event_id": events[0], "thread_key": "etf_flows"},
                            {"event_id": events[1], "thread_key": "exchange_security"},
                            {"event_id": "unknown", "thread_key": "etf_flows"}],
            "updates": [{"thread_key": "etf_flows", "title": "现货 ETF 资金流", "scope": "BTC", "status": "active",
                         "summary": "ETF 持续净流入", "stance": 1.7, "weight": 0.6,
                         "timeline_add": [{"date": "2026-12-05", "event": "流入创纪录"}],
                         "catalysts": [{"date": "2026-11-01", "what": "过去的事"}, {"date": None, "what": "下周数据"}],
                         "change_note": "record"}],
            "new_threads": [{"thread_key": "exchange_security", "title": "交易所安全", "scope": "BTC",
                             "status": "active", "summary": "被盗事件", "stance": -0.3, "weight": 0.4,
                             "timeline_add": [], "catalysts": [], "change_note": "new"},
                            {"thread_key": "Bad Key!", "title": "x", "scope": "BTC", "status": "active", "summary": "",
                             "stance": 0, "weight": 0, "timeline_add": [], "catalysts": [], "change_note": ""}],
        })

    clusterer = Clusterer(research, "live")
    clusterer.add("BTC", [_member(1, "2026-12-05 10:00", "etf inflows"),
                          _member(2, "2026-12-05 11:00", "exchange hack", direction=-0.7,
                                  event_type="security_incident", entities=["ExampleEx"])], {}, ts("2026-12-05 12:00"))
    events = clusterer.events_as_of("BTC", ts("2026-12-05 00:00"), ts("2026-12-05 12:00"))
    llm = LLMClient(research, run_label="live", transport=FakeTransport(answer))
    keeper = ThreadKeeper(research, llm, "live", model="claude-opus-5-5", now=lambda: ts("2026-12-05 12:00"))
    outcome = keeper.update(ts("2026-12-05 12:00"), "BTC", events, "price 90000")
    assert outcome.opened == ["exchange_security"] and outcome.assigned == 2
    threads = research.threads_as_of("live", ts("2026-12-05 12:00"))
    assert threads["etf_flows"].stance == 1.0  # clamped
    assert [c["what"] for c in threads["etf_flows"].catalysts] == ["下周数据"]  # past catalysts dropped
    assert "bad key!" not in threads
    assigned = {e.event_id: e.thread_key for e in clusterer.events_as_of("BTC", ts("2026-12-05 00:00"), ts("2026-12-05 12:00"))}
    assert sorted(assigned.values()) == ["etf_flows", "exchange_security"]
    # Weeks later with nothing new: quiet threads cool down, then close.
    quiet = ThreadKeeper(research, llm, "live", model="claude-opus-5-5", now=lambda: ts("2027-01-30 00:00"))
    quiet.update(ts("2026-12-25 00:00"), "BTC", [], "")
    assert research.threads_as_of("live", ts("2026-12-25 00:00"))["etf_flows"].status == "cooling"
    quiet.update(ts("2027-01-30 00:00"), "BTC", [], "")
    assert research.threads_as_of("live", ts("2027-01-30 00:00"))["etf_flows"].status == "closed"
    # The past is unchanged: the version read at 12:00 on 5 December is still the active one.
    assert research.threads_as_of("live", ts("2026-12-05 12:00"))["etf_flows"].status == "active"


# ------------------------------------------------------------- full cycles


class ModelBehaviour:
    """A fake model that answers every pipeline step."""

    def __init__(self):
        self.samples = itertools.cycle([0.1, 0.5])
        self.fail_synth = 0

    def __call__(self, params):
        purpose = purpose_of(params)
        if purpose == "extract":
            return extract_answer(params)
        if purpose == "threads":
            payload = json.loads(user_text(params))
            assignments, new_threads = [], []
            for event in payload["new_events"]:
                key = {"etf_flows": "etf_flows", "monetary_policy": "rates_path"}.get(event["type"], "exchange_security")
                assignments.append({"event_id": event["event_id"], "thread_key": key})
                if key == "exchange_security":
                    new_threads = [{"thread_key": key, "title": "交易所安全", "scope": "BTC", "status": "active",
                                    "summary": "交易所被盗", "stance": -0.4, "weight": 0.4, "timeline_add": [],
                                    "catalysts": [], "change_note": "new"}]
            updates = [{"thread_key": "etf_flows", "title": "现货 ETF 资金流", "scope": "BTC", "status": "active",
                        "summary": "ETF 资金持续流入", "stance": 0.5, "weight": 0.6,
                        "timeline_add": [{"date": payload["decision_time"][:10], "event": "流入创纪录"}],
                        "catalysts": [], "change_note": "inflows"}]
            return message({"assignments": assignments, "updates": updates, "new_threads": new_threads},
                           model=params["model"])
        if purpose == "synth":
            if self.fail_synth:
                self.fail_synth -= 1
                raise RuntimeError("overloaded")
            context = json.loads(params["messages"][0]["content"][0]["text"])
            ids = [e["event_id"] for e in context["events"]]
            return message({
                "section_updates": [
                    {"section": "summary", "new_text": "ETF 资金流入支撑偏多，交易所被盗带来短线风险。",
                     "reason": "ETF 流入创纪录", "evidence_event_ids": ids[:1]},
                    {"section": "bogus", "new_text": "x", "reason": "", "evidence_event_ids": []}],
                "bias_1d": 0.3, "bias_1w": 0.2, "bias_1m": 0.1, "conviction_1d": 0.5, "conviction_1w": 0.4,
                "conviction_1m": 0.3, "event_risk": 0.3, "novelty": 0.6, "dispersion": 0.2, "regime": "narrative",
                "thread_scores": [], "rationale": "资金流向偏多。", "evidence_event_ids": ids + ["e_unknown"],
                "watch_next": ["周三 CPI"]}, model=params["model"], inp=20000, out=4000, cache_write=18000)
        if purpose == "rebuild":
            return message({"state": {s: "重建文本" for s in ("summary", "macro", "flows_positioning", "narratives",
                                                               "risks", "levels_catalysts", "open_questions")},
                            "divergences": [{"section": "risks", "rolling_says": "风险低", "rebuild_says": "风险中等",
                                             "which_is_better_supported": "rebuild"}]}, model=params["model"])
        bias = next(self.samples)
        return message({"bias_1d": bias, "bias_1w": 0.2, "bias_1m": 0.1, "conviction_1d": 0.5, "conviction_1w": 0.4,
                        "conviction_1m": 0.3, "event_risk": 0.3, "novelty": 0.6, "dispersion": 0.2,
                        "regime": "leverage", "rationale": "样本"}, model=params["model"], cache_read=18000)


def _pipeline(tmp_path, news, instruments, clock, transport, **overrides):
    raw = load_settings(REPO_ROOT / "config").raw
    raw = json.loads(json.dumps(raw))
    for dotted, value in overrides.items():
        node = raw
        *parents, last = dotted.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[last] = value
    settings = Settings(raw)
    paths = Paths(tmp_path / "data")
    research = ResearchStore(paths.research_db)
    signals = SignalStore(paths.signals_db)
    llm = LLMClient(research, run_label="live", transport=transport, allow_fallbacks=True, now=clock) \
        if transport is not None else None
    return Pipeline(paths=paths, settings=settings, instruments=list(instruments.values()), news=news,
                    research=research, signals=signals, llm=llm, models=ModelPlan.live(settings), now=clock)


def test_live_cycles_end_to_end(tmp_path, news, instruments):
    clock = Clock(ts("2026-12-05 20:02"))
    behaviour = ModelBehaviour()
    transport = FakeTransport(behaviour)
    pipeline = _pipeline(tmp_path, news, instruments, clock, transport)
    as_of = ts("2026-12-05 20:00")

    [result] = pipeline.cycle("rolling", as_of)
    assert result.ok, result.error
    assert result.signals["bias_1d"] == 0.3  # median of 0.3 (main), 0.1 and 0.5 (samples)
    assert result.events == 3 and result.cost_usd > 0

    rows = pipeline.signals.rows(mode="live")
    assert sorted({(r.kind, r.horizon) for r in rows}) == sorted(
        (k, h) for k in ("rolling", "bottom_up") for h in ("1d", "1w", "1m"))
    rolling = [r for r in rows if r.kind == "rolling"]
    # The regime is a majority vote: the two extra samples said "leverage".
    assert rolling[0].model_id == "claude-opus-5-5" and rolling[0].regime == "leverage"
    assert rolling[0].valid_until == as_of + timedelta(hours=8)
    with sqlite3.connect(pipeline.paths.signals_db) as conn:
        seen = {kind: value for kind, value in conn.execute("SELECT kind, max_input_seen_at FROM signal_runs")}
        extra = json.loads(conn.execute("SELECT extra_json FROM signal_runs WHERE kind = 'rolling'").fetchone()[0])
    # The newest input either signal used is the 19:00 hack report, not the 21:00 item.
    assert seen == {"rolling": to_iso(ts("2026-12-05 19:00")), "bottom_up": to_iso(ts("2026-12-05 19:00"))}
    assert "e_unknown" not in extra["evidence_event_ids"] and extra["samples"] == 3

    # No model request at 20:00 contained the item first seen at 21:00 (it was extracted,
    # because extraction is context-free, but never shown to the threads or synthesis).
    for params, _ in transport.sent:
        if purpose_of(params) != "extract":
            assert "决策之后才出现的新闻" not in user_text(params)
    purposes = transport.purposes()
    assert purposes.count("threads") == 1 and purposes.count("synth") == 1 and purposes.count("sample") == 2

    # The two ETF reports from different outlets are one event; the Fed item joined rates_path.
    events = pipeline.clusterer.events_as_of("BTC", as_of - timedelta(days=1), as_of)
    etf = next(e for e in events if e.event_type == "etf_flows")
    assert etf.summary()["n_sources"] == 2 and etf.thread_key == "etf_flows"
    threads = pipeline.research.threads_as_of("live", as_of)
    assert "exchange_security" in threads and threads["etf_flows"].stance == 0.5
    state = pipeline.research.state_as_of("live", "BTC", as_of)
    assert state.version == 1 and state.state["summary"].startswith("ETF")

    with open(pipeline.paths.signals_csv, encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 6

    # Running the same decision again writes nothing.
    [again] = pipeline.cycle("rolling", as_of)
    assert again.skipped and len(pipeline.signals.rows(mode="live")) == 6

    # The daily run on Sunday: Fable 5.2, the weekly rebuild and the Chinese briefing.
    daily_at = ts("2026-12-06 00:10")
    clock.now = daily_at + timedelta(minutes=2)
    [daily] = pipeline.cycle("daily", daily_at)
    assert daily.ok, daily.error
    daily_rows = pipeline.signals.rows(mode="live", kind="daily")
    assert {r.model_id for r in daily_rows} == {"claude-fable-5-2"}
    assert daily_rows[0].valid_until == daily_at + timedelta(hours=26)
    assert pipeline.research.state_as_of("live#rebuild", "BTC", daily_at).state["risks"] == "重建文本"
    text = daily.briefing.read_text(encoding="utf-8")
    assert daily.briefing.name == "2026-12-06.md" and (daily.briefing.parent / "latest.md").is_file()
    for expected in ("比特币（BTC）每日研判 · 2026-12-06", "## 结论", "+0.30 偏多", "每周重建对照", "风险中等",
                     "现货比特币 ETF 单日净流入创纪录", "https://news.example/a1", "周三 CPI", "没有可用的行情数据"):
        assert expected in text, expected
    assert "决策之后才出现的新闻" in text  # visible by 00:10 the next day, so it belongs here


def test_budget_exhausted_keeps_only_the_code_signal(tmp_path, news, instruments):
    clock = Clock(ts("2026-12-05 20:02"))
    transport = FakeTransport(ModelBehaviour())
    pipeline = _pipeline(tmp_path, news, instruments, clock, transport, **{"ai.daily_budget_usd": 0})
    [result] = pipeline.cycle("rolling", ts("2026-12-05 20:00"))
    assert result.ok and not result.signals
    assert {r.kind for r in pipeline.signals.rows(mode="live")} == {"bottom_up"}
    assert set(transport.purposes()) == {"extract"}


def test_failed_synthesis_can_be_retried(tmp_path, news, instruments):
    clock = Clock(ts("2026-12-05 20:02"))
    behaviour = ModelBehaviour()
    behaviour.fail_synth = 1
    pipeline = _pipeline(tmp_path, news, instruments, clock, FakeTransport(behaviour))
    as_of = ts("2026-12-05 20:00")
    [first] = pipeline.cycle("rolling", as_of)
    assert not first.ok and "overloaded" in first.error
    assert {r.kind for r in pipeline.signals.rows(mode="live")} == {"bottom_up"}
    [second] = pipeline.cycle("rolling", as_of)
    assert second.ok, second.error
    assert {r.kind for r in pipeline.signals.rows(mode="live")} == {"bottom_up", "rolling"}
    runs = pipeline.research.synth_runs("live", "BTC", as_of - timedelta(hours=1), as_of)
    assert [r["status"] for r in runs] == ["failed", "ok"]


def test_live_signal_written_late_is_refused(tmp_path, news, instruments):
    # Two hours after the decision time a live row would be a replay in disguise.
    clock = Clock(ts("2026-12-05 22:00"))
    pipeline = _pipeline(tmp_path, news, instruments, clock, None)
    [result] = pipeline.cycle("rolling", ts("2026-12-05 20:00"))
    assert not result.ok and "replay" in result.error


# -------------------------------------------------------------------- CLI


def test_ai_commands_without_a_model(tmp_path, capsys):
    data = ["--data", str(tmp_path / "data")]
    assert cli.main([*data, "init"]) == 0
    assert cli.main([*data, "ai", "state"]) == 0
    assert "no state yet" in capsys.readouterr().out
    assert cli.main([*data, "ai", "spend"]) == 0
    assert cli.main([*data, "ai", "brief"]) == 1
    # A code-only cycle works with an empty archive and no market data.
    assert cli.main([*data, "ai", "cycle", "--no-model"]) == 0
    out = capsys.readouterr().out
    assert "BTC rolling" in out and "bias -" in out
    assert cli.main([*data, "signals", "show"]) == 0
    assert "bottom_up" in capsys.readouterr().out
    # A history window is a dry run with a cost estimate unless --yes is given (no API key needed).
    assert cli.main([*data, "ai", "extract", "--start", "2026-12-01", "--end", "2026-12-02"]) == 0
    assert "0 to extract" in capsys.readouterr().out
    assert cli.main([*data, "ai", "threads"]) == 0


def test_model_registry_prices():
    assert model_info("claude-haiku-5-5").cost(200_000, 1000) == pytest.approx((200_000 * 0.5 + 1000 * 2.5) / 1e6)
    assert model_info("claude-haiku-5-5").cost(50_000, 1000) == pytest.approx((50_000 * 0.1 + 1000 * 0.5) / 1e6)
    assert model_info("claude-fable-5-2").cost(1_000_000, 0, batch=True) == pytest.approx(4.0)
    with pytest.raises(KeyError, match="unknown model"):
        model_info("gpt-4")
    assert from_iso("2026-12-05T20:00:00Z") == ts("2026-12-05 20:00")
