"""One small HTTP client for all collectors: timeouts, a size cap and a single retry."""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import requests

from ..config import HttpSettings
from .base import FetchError

_RETRY_STATUSES = {429, 500, 502, 503, 504}
_URL_QUERY = re.compile(r"(https?://[^\s'\"?<>]+)\?[^\s'\"<>)]*")
_SECRET_PARAM = re.compile(r"((?:api_?key|app_?token|access_?token|token|key|secret|password|signature)=)[^&\s'\"<>)]+",
                           re.IGNORECASE)


def redact(text: str) -> str:
    """Error text without query strings or secret parameters (FRED puts its key in the URL).

    Error messages end up in logs, ``status/run.json`` and backups.
    """
    return _SECRET_PARAM.sub(r"\1***", _URL_QUERY.sub(r"\1?…", str(text)))


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str]
    content: bytes
    url: str


class HttpClient:
    def __init__(
        self,
        settings: HttpSettings | None = None,
        *,
        session: requests.Session | None = None,
        max_bytes: int = 20 * 1024 * 1024,
        retries: int = 1,
        retry_wait: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings or HttpSettings()
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": self.settings.user_agent})
        self.max_bytes = max_bytes
        self.retries = retries
        self.retry_wait = retry_wait
        self._sleep = sleep_fn

    @property
    def _timeout(self) -> tuple[float, float]:
        return (self.settings.connect_timeout, self.settings.read_timeout)

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> HttpResponse:
        """GET a small document into memory. Network failures become :class:`FetchError`."""
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            if attempt:
                self._sleep(self.retry_wait * attempt)
            try:
                with self.session.get(
                    url, params=params, headers=headers, timeout=self._timeout, stream=True
                ) as response:
                    if response.status_code in _RETRY_STATUSES and attempt < self.retries:
                        last_error = FetchError(
                            f"HTTP {response.status_code}", http_status=response.status_code
                        )
                        continue
                    chunks, size = [], 0
                    for chunk in response.iter_content(65536):
                        size += len(chunk)
                        if size > self.max_bytes:
                            raise FetchError(
                                f"response larger than {self.max_bytes} bytes",
                                http_status=response.status_code,
                            )
                        chunks.append(chunk)
                    return HttpResponse(
                        response.status_code, response.headers, b"".join(chunks), response.url
                    )
            except requests.RequestException as exc:
                last_error = FetchError(redact(f"{type(exc).__name__}: {exc}"))
        assert last_error is not None
        raise last_error

    def download(self, url: str, dest: Path) -> tuple[int, str | None]:
        """Stream a file to ``dest``. Returns ``(status, sha256)``; no file unless 200."""
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            if attempt:
                self._sleep(self.retry_wait * attempt)
            try:
                with self.session.get(url, timeout=self._timeout, stream=True) as response:
                    status = response.status_code
                    if status in _RETRY_STATUSES and attempt < self.retries:
                        last_error = FetchError(f"HTTP {status}", http_status=status)
                        continue
                    if status != 200:
                        return status, None
                    digest = hashlib.sha256()
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open("wb") as handle:
                        for chunk in response.iter_content(1 << 20):
                            digest.update(chunk)
                            handle.write(chunk)
                    return status, digest.hexdigest()
            except requests.RequestException as exc:
                dest.unlink(missing_ok=True)
                last_error = FetchError(redact(f"{type(exc).__name__}: {exc}"))
        assert last_error is not None
        raise last_error
