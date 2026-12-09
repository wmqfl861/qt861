"""UTC time helpers.

Every timestamp in storage is a fixed-width UTC string, ``YYYY-MM-DDTHH:MM:SS.mmmZ``.
Fixed width means that comparing two stored strings compares the two instants, which
the point-in-time queries rely on.
"""

from __future__ import annotations

from datetime import datetime, timezone

UTC = timezone.utc


def utc_now() -> datetime:
    return datetime.now(UTC)


def to_iso(dt: datetime) -> str:
    """Format an aware datetime as the storage string (millisecond precision, UTC)."""
    if dt.tzinfo is None:
        raise ValueError("naive datetime: every timestamp must carry a timezone")
    dt = dt.astimezone(UTC)
    return f"{dt:%Y-%m-%dT%H:%M:%S}.{dt.microsecond // 1000:03d}Z"


def from_iso(value: str) -> datetime:
    """Parse a storage string, or any ISO-8601 string with an offset, into UTC."""
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        raise ValueError(f"timestamp without timezone: {value!r}")
    return dt.astimezone(UTC)


def opt_iso(dt: datetime | None) -> str | None:
    return None if dt is None else to_iso(dt)
