from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qt861.collect.http import HttpResponse

FIXTURES = Path(__file__).parent / "fixtures"
UTC = timezone.utc


def ts(text: str) -> datetime:
    """'2026-12-09 10:00' -> aware UTC datetime."""
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


class Clock:
    """A controllable clock for collectors and stores."""

    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs) -> datetime:
        self.now += timedelta(**kwargs)
        return self.now

    def set(self, moment: datetime) -> datetime:
        self.now = moment
        return self.now


@dataclass
class FakeHttp:
    """Routes GET requests to a handler; records every call."""

    handler: Callable[[str, dict, dict], HttpResponse]
    calls: list = field(default_factory=list)

    def get(self, url, *, params=None, headers=None):
        params = dict(params or {})
        headers = dict(headers or {})
        self.calls.append((url, params, headers))
        return self.handler(url, params, headers)


def response(body, status: int = 200, headers: dict | None = None, url: str = "https://x") -> HttpResponse:
    if isinstance(body, (dict, list)):
        body = json.dumps(body).encode("utf-8")
    elif isinstance(body, str):
        body = body.encode("utf-8")
    return HttpResponse(status, headers or {}, body, url)


@pytest.fixture(autouse=True)
def _no_ai_endpoint_from_the_environment(monkeypatch):
    """Tests run with the default endpoint (Anthropic), even on a machine whose
    environment points the model calls elsewhere."""
    for name in ("QT861_AI_BASE_URL", "QT861_AI_API_KEY", "QT861_AI_MODEL", "QT861_AI_EFFORT"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def clock():
    return Clock(ts("2026-12-09 10:00"))
