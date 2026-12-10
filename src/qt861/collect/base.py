"""What every collector returns and how the runner talks to it."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from ..config import SourceConfig
from ..store.news_db import IngestStats, Item, SourceState

__all__ = ["Collector", "FetchError", "FetchResult", "Item", "SourceState"]


class FetchError(Exception):
    """A fetch that produced nothing usable. The runner logs it and moves on."""

    def __init__(self, message: str, *, http_status: int | None = None) -> None:
        super().__init__(message)
        self.http_status = http_status


@dataclass
class FetchResult:
    items: list[Item]
    #: When the response body was fully received. It becomes ``first_seen_at``.
    received_at: datetime
    http_status: int | None = None
    not_modified: bool = False
    #: Conditional-request state to remember for the next fetch.
    state: SourceState = field(default_factory=SourceState)
    #: The response hit a size cap, so the source may hold more than was returned.
    truncated: bool = False


class Collector(Protocol):
    source: SourceConfig

    def fetch(self, state: SourceState) -> FetchResult:
        """Fetch once. Raise :class:`FetchError` when nothing usable came back."""
        ...

    def possible_gap(
        self, result: FetchResult, stats: IngestStats, last_ok_at: datetime | None
    ) -> bool:
        """True when items may have been missed between the last good fetch and this one."""
        ...
