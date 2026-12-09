"""JSON schemas for the structured outputs.

The API enforces types, enums and required fields, but not numeric ranges or string
lengths; the code clamps numbers after parsing. Every object needs
``additionalProperties: false``.
"""

from __future__ import annotations

EVENT_TYPES = (
    "monetary_policy", "macro_data", "fiscal_trade", "geopolitics", "regulation_legal",
    "etf_flows", "corporate_treasury", "institutional_adoption", "exchange_custody",
    "stablecoin", "security_incident", "mining_onchain", "market_structure",
    "derivatives_liquidations", "technology_protocol", "price_commentary",
    "influencer_opinion", "other",
)
CLAIM_TYPES = ("official", "fact", "analysis", "opinion", "rumor", "promotional")
IMPACT_HORIZONS = ("intraday", "days", "weeks", "months")
REGIMES = ("macro", "narrative", "leverage", "calm")
THREAD_STATUS = ("active", "cooling", "closed")
STATE_SECTIONS = (
    "summary", "macro", "flows_positioning", "narratives", "risks", "levels_catalysts",
    "open_questions",
)


def _obj(properties: dict, required: list[str] | None = None) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": required if required is not None else list(properties),
        "properties": properties,
    }


def _nullable(schema: dict) -> dict:
    return {"anyOf": [schema, {"type": "null"}]}


NUMBER = {"type": "number"}
STRING = {"type": "string"}
STRINGS = {"type": "array", "items": STRING}


def extract_schema(instruments: list[str]) -> dict:
    return _obj({
        "relevant": {"type": "boolean"},
        "instruments": {"type": "array", "items": {"type": "string", "enum": list(instruments)}},
        "event_type": {"type": "string", "enum": list(EVENT_TYPES)},
        "claim_type": {"type": "string", "enum": list(CLAIM_TYPES)},
        "direction": NUMBER,
        "strength": NUMBER,
        "credibility": NUMBER,
        "horizon": {"type": "string", "enum": list(IMPACT_HORIZONS)},
        "novelty_hint": {"type": "string", "enum": ["new", "follow_up", "recap"]},
        "entities": STRINGS,
        "event_key": STRING,
        "catalyst": _nullable(_obj({"date": STRING, "what": STRING})),
        "summary": STRING,
    })


THREAD_FIELDS = {
    "title": STRING,
    "scope": STRING,
    "status": {"type": "string", "enum": list(THREAD_STATUS)},
    "summary": STRING,
    "stance": NUMBER,
    "weight": NUMBER,
    "timeline_add": {"type": "array", "items": _obj({"date": STRING, "event": STRING})},
    "catalysts": {"type": "array", "items": _obj({"date": _nullable(STRING), "what": STRING})},
    "change_note": STRING,
}


def threads_schema() -> dict:
    return _obj({
        "assignments": {"type": "array", "items": _obj({"event_id": STRING, "thread_key": STRING})},
        "updates": {"type": "array", "items": _obj({"thread_key": STRING, **THREAD_FIELDS})},
        "new_threads": {"type": "array", "items": _obj({"thread_key": STRING, **THREAD_FIELDS})},
    })


SIGNAL_FIELDS = {
    "bias_1d": NUMBER, "bias_1w": NUMBER, "bias_1m": NUMBER,
    "conviction_1d": NUMBER, "conviction_1w": NUMBER, "conviction_1m": NUMBER,
    "event_risk": NUMBER, "novelty": NUMBER, "dispersion": NUMBER,
    "regime": {"type": "string", "enum": list(REGIMES)},
}


def synth_schema() -> dict:
    return _obj({
        "section_updates": {"type": "array", "items": _obj({
            "section": {"type": "string", "enum": list(STATE_SECTIONS)},
            "new_text": STRING,
            "reason": STRING,
            "evidence_event_ids": STRINGS,
        })},
        **SIGNAL_FIELDS,
        "thread_scores": {"type": "array", "items": _obj({"thread_key": STRING, "stance": NUMBER, "weight": NUMBER})},
        "rationale": STRING,
        "evidence_event_ids": STRINGS,
        "watch_next": STRINGS,
    })


def signals_only_schema() -> dict:
    return _obj({**SIGNAL_FIELDS, "rationale": STRING})


def rebuild_schema() -> dict:
    return _obj({
        "state": _obj({section: STRING for section in STATE_SECTIONS}),
        "divergences": {"type": "array", "items": _obj({
            "section": {"type": "string", "enum": list(STATE_SECTIONS)},
            "rolling_says": STRING,
            "rebuild_says": STRING,
            "which_is_better_supported": {"type": "string", "enum": ["rolling", "rebuild", "unclear"]},
        })},
    })
