"""A fake Claude API for the tests: answers every pipeline step deterministically."""

from __future__ import annotations

import itertools
import json
import re
from types import SimpleNamespace as NS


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


def schema_of(params) -> dict:
    """The answer schema: in ``output_config.format``, or (a model without structured
    output, such as GLM-5.4) at the end of the system prompt."""
    fmt = (params.get("output_config") or {}).get("format")
    if fmt:
        return fmt["schema"]
    return json.loads(params["system"][0]["text"].split("with every required field present:\n", 1)[1])


def purpose_of(params) -> str:
    props = schema_of(params)["properties"]
    for key, name in (("relevant", "extract"), ("assignments", "threads"), ("section_updates", "synth"),
                      ("divergences", "rebuild"), ("x", "test")):
        if key in props:
            if name == "synth" and "Task: signals only" in user_text(params):
                return "sample"  # same schema as the main call (shared cache), different task line
            return name
    return "sample"


def user_text(params) -> str:
    return "\n".join(block["text"] for block in params["messages"][0]["content"])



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
