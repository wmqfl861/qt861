"""Configuration: where data lives, which sources are collected, and the instruments.

Three kinds of files, all under ``config/`` in the repository:

* ``sources.yaml``         news sources for the collector (RSS, GDELT, X, BlockBeats);
* ``instruments/*.yaml``   one file per instrument (Bitcoin first, others later);
* ``settings.yaml``        market data, AI models and schedule settings.

Secrets never live in these files. API keys come from environment variables
(``X_BEARER_TOKEN``, ``ANTHROPIC_API_KEY``, ``FRED_API_KEY``), optionally loaded from a
``.env`` file next to the data directory, which git ignores.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

#: Deliberately generic. Set ``http.user_agent`` or ``QT861_USER_AGENT`` when a site
#: asks automated clients to identify themselves (sec.gov does).
DEFAULT_USER_AGENT = "Mozilla/5.0 (compatible; feed-collector/0.1)"

SOURCE_KINDS = ("rss", "gdelt", "x", "blockbeats")
CATEGORIES = ("media", "official", "person", "index", "social", "flash")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")

#: Repository root when running from a checkout (``src/qt861/config.py`` -> repo).
REPO_ROOT = Path(__file__).resolve().parents[2]


class ConfigError(ValueError):
    pass


# --------------------------------------------------------------------------- paths


@dataclass(frozen=True)
class Paths:
    """Every file the system writes lives under one data directory, outside git."""

    root: Path

    @property
    def news_db(self) -> Path:
        return self.root / "news" / "news.db"

    @property
    def research_db(self) -> Path:
        return self.root / "research" / "research.db"

    @property
    def signals_db(self) -> Path:
        return self.root / "signals" / "signals.db"

    @property
    def signals_csv(self) -> Path:
        return self.root / "signals" / "signal_table.csv"

    @property
    def market(self) -> Path:
        return self.root / "market"

    @property
    def macro(self) -> Path:
        return self.root / "macro"

    @property
    def imports(self) -> Path:
        """Drop folder for files exported by the local MT5 agent."""
        return self.root / "imports"

    @property
    def briefings(self) -> Path:
        return self.root / "briefings"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def cache(self) -> Path:
        """Downloaded raw files (zip archives); safe to delete."""
        return self.root / "cache"

    @property
    def check(self) -> Path:
        """Test decisions (``run --once``, ``ai cycle`` without ``--live``): their own
        signal database and briefings, never the live signal table; safe to delete."""
        return self.root / "check"


def resolve_paths(data_dir: str | os.PathLike | None = None) -> Paths:
    """Data directory: the argument, else ``QT861_DATA_DIR``, else ``./data``."""
    root = Path(data_dir or os.environ.get("QT861_DATA_DIR") or "data")
    return Paths(root.expanduser().resolve())


def resolve_config_dir(config_dir: str | os.PathLike | None = None) -> Path:
    """Config directory: the argument, else ``QT861_CONFIG_DIR``, else ``<repo>/config``."""
    if config_dir:
        return Path(config_dir).expanduser().resolve()
    env = os.environ.get("QT861_CONFIG_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return REPO_ROOT / "config"


def load_dotenv(path: str | os.PathLike) -> int:
    """Load ``KEY=VALUE`` lines into ``os.environ`` without overriding what is set.

    Small on purpose: comments, blank lines and optional quotes, nothing else.
    Returns how many variables were set.
    """
    path = Path(path)
    if not path.is_file():
        return 0
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
            count += 1
    return count


# ---------------------------------------------------------------------- yaml utils


def read_yaml(path: str | os.PathLike) -> Any:
    path = Path(path)
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc


# ----------------------------------------------------------------- news sources


@dataclass(frozen=True)
class HttpSettings:
    user_agent: str = DEFAULT_USER_AGENT
    connect_timeout: float = 10.0
    read_timeout: float = 30.0


@dataclass(frozen=True)
class SourceConfig:
    id: str
    kind: str
    name: str
    category: str
    interval_seconds: int
    enabled: bool = True
    lang: str | None = None
    #: rss and blockbeats: the endpoint address.
    url: str | None = None
    #: gdelt: DOC 2.0 query, rolling window in minutes, and the page size (API maximum 250).
    query: str | None = None
    timespan_minutes: int | None = None
    max_records: int = 250
    #: Date on which a person last confirmed the address works, or None if never checked.
    verified: str | None = None
    #: Instruments this source is relevant to; empty means "route by keywords".
    instruments: tuple[str, ...] = ()
    #: Kind-specific settings (x: watchlist, query_suffix, ...; blockbeats: type, size).
    options: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CollectConfig:
    http: HttpSettings
    sources: tuple[SourceConfig, ...]
    base_dir: Path = Path(".")

    def enabled_sources(self) -> tuple[SourceConfig, ...]:
        return tuple(source for source in self.sources if source.enabled)

    def source(self, source_id: str) -> SourceConfig:
        for source in self.sources:
            if source.id == source_id:
                return source
        raise KeyError(source_id)


def load_collect_config(path: str | os.PathLike) -> CollectConfig:
    path = Path(path)
    raw = read_yaml(path) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")

    http_raw = raw.get("http") or {}
    http = HttpSettings(
        user_agent=os.environ.get("QT861_USER_AGENT")
        or http_raw.get("user_agent")
        or DEFAULT_USER_AGENT,
        connect_timeout=float(http_raw.get("connect_timeout", 10.0)),
        read_timeout=float(http_raw.get("read_timeout", 30.0)),
    )

    defaults = raw.get("defaults") or {}
    default_interval = int(defaults.get("interval_seconds", 300))
    entries = raw.get("sources") or []
    if not isinstance(entries, list) or not entries:
        raise ConfigError(f"{path}: 'sources' must be a non-empty list")

    sources: list[SourceConfig] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        source = _parse_source(entry, index, default_interval, path)
        if source.id in seen:
            raise ConfigError(f"{path}: duplicate source id {source.id!r}")
        seen.add(source.id)
        sources.append(source)
    return CollectConfig(http=http, sources=tuple(sources), base_dir=path.parent)


_KNOWN_SOURCE_KEYS = {
    "id", "kind", "name", "category", "interval_seconds", "enabled", "lang", "url", "query",
    "timespan_minutes", "max_records", "verified", "instruments", "note",
}


def _parse_source(entry: Any, index: int, default_interval: int, path: Path) -> SourceConfig:
    where = f"{path}: sources[{index}]"
    if not isinstance(entry, dict):
        raise ConfigError(f"{where}: expected a mapping")
    source_id = str(entry.get("id") or "")
    if not _ID_RE.match(source_id):
        raise ConfigError(f"{where}: id {source_id!r} must match [a-z0-9][a-z0-9_]*")
    where = f"{path}: source {source_id!r}"
    kind = entry.get("kind")
    if kind not in SOURCE_KINDS:
        raise ConfigError(f"{where}: kind must be one of {SOURCE_KINDS}, got {kind!r}")
    category = entry.get("category")
    if category not in CATEGORIES:
        raise ConfigError(f"{where}: category must be one of {CATEGORIES}, got {category!r}")
    interval = int(entry.get("interval_seconds", default_interval))
    if interval < 30:
        raise ConfigError(f"{where}: interval_seconds must be at least 30")

    url = entry.get("url")
    query = entry.get("query")
    timespan = entry.get("timespan_minutes")
    max_records = int(entry.get("max_records", 250))
    if kind in ("rss", "blockbeats"):
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise ConfigError(f"{where}: a {kind} source needs an http(s) url")
    if kind == "gdelt":
        if not isinstance(query, str) or not query.strip():
            raise ConfigError(f"{where}: a gdelt source needs a query")
        if timespan is None or int(timespan) < 15:
            raise ConfigError(f"{where}: timespan_minutes must be at least 15 (API minimum)")
        timespan = int(timespan)
        if timespan * 60 <= interval:
            raise ConfigError(
                f"{where}: timespan_minutes must cover more than one interval, "
                "otherwise consecutive fetches leave a hole"
            )
        if not 1 <= max_records <= 250:
            raise ConfigError(f"{where}: max_records must be between 1 and 250")
    if kind == "x":
        if not entry.get("watchlist"):
            raise ConfigError(f"{where}: an x source needs a watchlist file")

    instruments = entry.get("instruments") or ()
    if isinstance(instruments, str):
        instruments = (instruments,)
    options = {key: value for key, value in entry.items() if key not in _KNOWN_SOURCE_KEYS}
    verified = entry.get("verified")
    return SourceConfig(
        id=source_id,
        kind=kind,
        name=str(entry.get("name") or source_id),
        category=category,
        interval_seconds=interval,
        enabled=bool(entry.get("enabled", True)),
        lang=entry.get("lang"),
        url=url,
        query=query.strip() if isinstance(query, str) else None,
        timespan_minutes=timespan,
        max_records=max_records,
        verified=str(verified) if verified else None,
        instruments=tuple(str(code).upper() for code in instruments),
        options=options,
    )


# -------------------------------------------------------------------- watchlists


@dataclass(frozen=True)
class WatchedAccount:
    username: str
    name: str
    role: str
    #: Date the account joined the list. Replays must not use an account before it.
    added: str
    core: bool = False
    note: str | None = None


def load_watchlist(path: str | os.PathLike) -> tuple[WatchedAccount, ...]:
    path = Path(path)
    raw = read_yaml(path) or {}
    entries = raw.get("accounts") if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ConfigError(f"{path}: 'accounts' must be a non-empty list")
    default_added = str(raw.get("added") or "")
    accounts: list[WatchedAccount] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not entry.get("username"):
            raise ConfigError(f"{path}: accounts[{index}] needs a username")
        username = str(entry["username"]).lstrip("@")
        if not re.fullmatch(r"[A-Za-z0-9_]{1,15}", username):
            raise ConfigError(f"{path}: {username!r} is not a valid X username")
        if username.lower() in seen:
            raise ConfigError(f"{path}: duplicate account {username!r}")
        seen.add(username.lower())
        added = str(entry.get("added") or default_added)
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", added):
            raise ConfigError(f"{path}: {username!r} needs an 'added' date (YYYY-MM-DD)")
        accounts.append(
            WatchedAccount(
                username=username,
                name=str(entry.get("name") or username),
                role=str(entry.get("role") or "other"),
                added=added,
                core=bool(entry.get("core", False)),
                note=entry.get("note"),
            )
        )
    return tuple(accounts)


# ------------------------------------------------------------------- instruments


@dataclass(frozen=True)
class InstrumentConfig:
    """One tradable instrument. Code is shared; everything specific lives here."""

    code: str
    name: str
    asset_class: str
    enabled: bool
    #: "always" (24/7). Weekly sessions for markets that close are not implemented yet
    #: (docs/architecture.md, section 8).
    sessions: Any
    research_price: dict
    reference_prices: tuple[dict, ...]
    derivatives: dict
    broker: dict
    news: dict
    calendar: dict
    cftc: dict
    fred_series: tuple[str, ...]
    macro_threads: tuple[str, ...]
    thread_seeds: tuple[dict, ...]
    signals: dict
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def keywords(self) -> tuple[str, ...]:
        return tuple(str(word).lower() for word in self.news.get("keywords") or ())

    @property
    def horizons(self) -> tuple[str, ...]:
        return tuple(self.signals.get("horizons") or ("1d", "1w", "1m"))


def _sessions(path, value):
    if value != "always":
        raise ConfigError(f"{path}: sessions must be 'always' for now; weekly sessions for markets "
                          "that close are not implemented yet (docs/architecture.md, section 8)")
    return value


def load_instrument(path: str | os.PathLike) -> InstrumentConfig:
    path = Path(path)
    raw = read_yaml(path) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping")
    code = str(raw.get("code") or "").upper()
    if not re.fullmatch(r"[A-Z0-9_]{2,16}", code):
        raise ConfigError(f"{path}: 'code' must be 2-16 upper-case letters or digits")
    research_price = raw.get("research_price") or {}
    if not isinstance(research_price, dict) or not research_price.get("source"):
        raise ConfigError(f"{path}: research_price.source is required")
    return InstrumentConfig(
        code=code,
        name=str(raw.get("name") or code),
        asset_class=str(raw.get("asset_class") or "other"),
        enabled=bool(raw.get("enabled", True)),
        sessions=_sessions(path, raw.get("sessions", "always")),
        research_price=research_price,
        reference_prices=tuple(raw.get("reference_prices") or ()),
        derivatives=dict(raw.get("derivatives") or {}),
        broker=dict(raw.get("broker") or {}),
        news=dict(raw.get("news") or {}),
        calendar=dict(raw.get("calendar") or {}),
        cftc=dict(raw.get("cftc") or {}),
        fred_series=tuple(raw.get("fred_series") or ()),
        macro_threads=tuple(raw.get("macro_threads") or ()),
        thread_seeds=tuple(raw.get("thread_seeds") or ()),
        signals=dict(raw.get("signals") or {}),
        raw=raw,
    )


def load_instruments(config_dir: str | os.PathLike) -> dict[str, InstrumentConfig]:
    folder = Path(config_dir) / "instruments"
    found: dict[str, InstrumentConfig] = {}
    for path in sorted(folder.glob("*.yaml")):
        instrument = load_instrument(path)
        if instrument.code in found:
            raise ConfigError(f"{path}: duplicate instrument code {instrument.code}")
        found[instrument.code] = instrument
    return found


# ---------------------------------------------------------------------- settings


@dataclass(frozen=True)
class Settings:
    """``settings.yaml``: market data, AI and schedule. Missing keys use defaults."""

    raw: dict

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node


def load_settings(config_dir: str | os.PathLike) -> Settings:
    path = Path(config_dir) / "settings.yaml"
    if not path.is_file():
        return Settings({})
    raw = read_yaml(path) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping")
    return Settings(raw)
