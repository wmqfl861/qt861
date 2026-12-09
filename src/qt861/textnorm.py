"""Text normalisation shared by the collectors.

The content hash decides whether a re-fetched item is a new version, so it is computed
on normalised text: markup, whitespace and tracking parameters must not create versions.
"""

from __future__ import annotations

import hashlib
import re
from html import unescape
from html.parser import HTMLParser
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_WS = re.compile(r"\s+")
_BLOCK_TAGS = {
    "p", "br", "div", "li", "ul", "ol", "tr", "table", "blockquote", "section", "article",
    "h1", "h2", "h3", "h4", "h5", "h6", "figure", "figcaption", "hr",
}
_SKIP_TAGS = {"script", "style", "noscript", "iframe", "svg"}
_TRACKING_PREFIXES = ("utm_",)
_TRACKING_KEYS = {"fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid", "igshid", "yclid"}


def normalize_ws(text: str | None) -> str:
    """Collapse every run of whitespace to one space and trim."""
    return _WS.sub(" ", text or "").strip()


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag in _BLOCK_TAGS:
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in _BLOCK_TAGS:
            self._parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data)

    def text(self) -> str:
        return normalize_ws("".join(self._parts))


def html_to_text(html: str | None) -> str:
    """Strip tags and entities from an HTML fragment and return plain text."""
    if not html:
        return ""
    if "<" not in html and "&" not in html:
        return normalize_ws(html)
    parser = _TextExtractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        # A malformed fragment must not lose the item: fall back to a crude strip.
        return normalize_ws(unescape(re.sub(r"<[^>]*>", " ", html)))
    return parser.text()


def canonical_url(url: str | None) -> str | None:
    """Drop the fragment and tracking parameters, lower-case the scheme and host."""
    if not url:
        return None
    url = url.strip()
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    if not parts.scheme or not parts.netloc:
        return url
    query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if key.lower() not in _TRACKING_KEYS and not key.lower().startswith(_TRACKING_PREFIXES)
    ]
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), parts.path, urlencode(query), "")
    )


def content_hash(title: str | None, text: str | None) -> str:
    """Hash of the normalised title and body: equal hash means the same version."""
    payload = normalize_ws(title) + "\n" + normalize_ws(text)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
