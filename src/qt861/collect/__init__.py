"""News collection: fetch sources on a schedule into the point-in-time archive."""

from .base import Collector, FetchError, FetchResult
from .gdelt import GdeltCollector
from .http import HttpClient, HttpResponse
from .rss import RssCollector
from .runner import Runner, SourceOutcome, build_collectors

__all__ = [
    "Collector",
    "FetchError",
    "FetchResult",
    "GdeltCollector",
    "HttpClient",
    "HttpResponse",
    "RssCollector",
    "Runner",
    "SourceOutcome",
    "build_collectors",
]
