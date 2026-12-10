"""Binance public data (data.binance.vision): list, download, verify and convert to Parquet.

Facts checked against the real files on 2026-12-09:

* path: ``data/{spot|futures/um}/{monthly|daily}/{dataset}/{SYMBOL}/[{interval}/]``
  ``{SYMBOL}-{interval or dataset}-{YYYY-MM or YYYY-MM-DD}.zip``, each zip with a
  ``.CHECKSUM`` file next to it (``<sha256>  <file name>``);
* the monthly file of a month appears some days into the next month, so the newest
  months come from daily files; funding rates exist only as monthly files and the
  futures ``metrics`` only as daily files;
* spot and futures files have the same names, so they are stored in separate folders;
* some files have a header row and some do not, and spot timestamps switched from
  milliseconds to microseconds in 2025. The parser looks at each file's content instead
  of trusting dates.

The official address cannot be reached from the cloud research environment; the same
bucket answers at ``https://s3-ap-northeast-1.amazonaws.com/data.binance.vision``.
Listing always uses that S3 address (the download site's own index page does too).
"""

from __future__ import annotations

import io
import logging
import re
import threading
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from ..clock import utc_now
from ..collect.base import FetchError
from .store import SeriesKey, read_metadata, write_parquet

logger = logging.getLogger(__name__)

PARSER_VERSION = 1
DEFAULT_DOWNLOAD_URL = "https://data.binance.vision"
DEFAULT_LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
_S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
_PERIOD_RE = re.compile(r"-(\d{4}-\d{2}(?:-\d{2})?)\.zip$")

KLINE_NAMES = (
    "open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
    "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
)
FUNDING_NAMES = ("calc_time", "funding_interval_hours", "last_funding_rate")
METRICS_NAMES = (
    "create_time", "symbol", "sum_open_interest", "sum_open_interest_value",
    "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
    "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
)
SPOT_AGG_NAMES = (
    "agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time",
    "is_buyer_maker", "is_best_match",
)
UM_AGG_NAMES = SPOT_AGG_NAMES[:-1]

#: Time column of each dataset (the key of its rows).
TIME_COLUMN = {
    "klines": "open_time",
    "fundingRate": "calc_time",
    "metrics": "create_time",
    "aggTrades": "transact_time",
}


@dataclass(frozen=True)
class ArchiveDataset:
    market: str  # "spot" or "um" (USD-M futures)
    dataset: str  # "klines", "fundingRate", "metrics" or "aggTrades"
    symbol: str
    interval: str | None = None
    start: str | None = None  # earliest month, "YYYY-MM"

    def __post_init__(self) -> None:
        if self.market not in ("spot", "um"):
            raise ValueError(f"market must be spot or um, got {self.market!r}")
        if self.dataset not in TIME_COLUMN:
            raise ValueError(f"unknown dataset {self.dataset!r}")
        if self.dataset == "klines" and not self.interval:
            raise ValueError("klines need an interval")

    @classmethod
    def from_dict(cls, raw: dict) -> ArchiveDataset:
        return cls(
            market=str(raw["market"]), dataset=str(raw["dataset"]), symbol=str(raw["symbol"]),
            interval=raw.get("interval"), start=str(raw["start"]) if raw.get("start") else None,
        )

    @property
    def remote_market(self) -> str:
        return "spot" if self.market == "spot" else "futures/um"

    @property
    def time_column(self) -> str:
        return TIME_COLUMN[self.dataset]

    @property
    def series(self) -> SeriesKey:
        return SeriesKey("binance", self.market, self.dataset, self.symbol, self.interval)

    def prefix(self, frequency: str) -> str:
        parts = ["data", self.remote_market, frequency, self.dataset, self.symbol]
        if self.interval:
            parts.append(self.interval)
        return "/".join(parts) + "/"

    def describe(self) -> str:
        return self.series.describe()


@dataclass(frozen=True)
class RemoteFile:
    key: str
    period: str  # "YYYY-MM" or "YYYY-MM-DD"
    size: int = 0

    @property
    def monthly(self) -> bool:
        return len(self.period) == 7

    @property
    def name(self) -> str:
        return self.key.rsplit("/", 1)[-1]


@dataclass
class DownloadReport:
    dataset: str
    planned: int = 0
    downloaded: int = 0
    skipped: int = 0
    rows: int = 0
    failed: list[str] = field(default_factory=list)
    merged_months: list[str] = field(default_factory=list)
    #: Present files whose CHECKSUM could not be read with ``--verify``: kept, not checked.
    unverified: list[str] = field(default_factory=list)

    def describe(self) -> str:
        text = (
            f"{self.dataset}: {self.downloaded} downloaded ({self.rows} rows), "
            f"{self.skipped} already present"
        )
        if self.merged_months:
            text += f", {len(self.merged_months)} month(s) merged from daily files"
        if self.unverified:
            text += f", {len(self.unverified)} NOT VERIFIED (no CHECKSUM): {', '.join(self.unverified[:5])}"
        if self.failed:
            text += f", {len(self.failed)} FAILED: {', '.join(self.failed[:5])}"
        return text


# ---------------------------------------------------------------------- listing


def list_files(http, list_url: str, prefix: str) -> list[RemoteFile]:
    """Every zip under ``prefix`` (CHECKSUM files left out), following S3 pagination."""
    files: list[RemoteFile] = []
    marker = ""
    while True:
        params = {"prefix": prefix, "delimiter": "/", "max-keys": "1000"}
        if marker:
            params["marker"] = marker
        response = http.get(list_url.rstrip("/"), params=params)
        if response.status != 200:
            raise FetchError(f"listing {prefix}: HTTP {response.status}", http_status=response.status)
        root = ET.fromstring(response.content)
        keys = []
        for node in root.iter(f"{_S3_NS}Contents"):
            key = node.findtext(f"{_S3_NS}Key") or ""
            keys.append(key)
            if not key.endswith(".zip"):
                continue
            period = _period_of(key)
            if period:
                files.append(RemoteFile(key, period, int(node.findtext(f"{_S3_NS}Size") or 0)))
        truncated = (root.findtext(f"{_S3_NS}IsTruncated") or "").lower() == "true"
        if not truncated or not keys:
            return files
        marker = root.findtext(f"{_S3_NS}NextMarker") or keys[-1]


def _period_of(key: str) -> str | None:
    """``...-2026-11.zip`` (monthly) or ``...-2026-11-05.zip`` (daily)."""
    match = _PERIOD_RE.search(key)
    return match.group(1) if match else None


# --------------------------------------------------------------------- planning


def plan(
    dataset: ArchiveDataset,
    monthly: Iterable[RemoteFile],
    daily: Iterable[RemoteFile],
    *,
    start: date,
    end: date,
) -> list[RemoteFile]:
    """Files covering ``[start, end]``: the monthly file where one exists, else daily files."""
    first_month = start.strftime("%Y-%m")
    last_month = end.strftime("%Y-%m")
    by_month = {f.period: f for f in monthly if first_month <= f.period <= last_month}
    chosen = list(by_month.values())
    first_day, last_day = start.isoformat(), end.isoformat()
    for item in daily:
        if item.period[:7] in by_month or not first_day <= item.period <= last_day:
            continue
        chosen.append(item)
    return sorted(chosen, key=lambda f: f.period)


def target_path(dataset: ArchiveDataset, market_dir: Path, period: str) -> Path:
    return dataset.series.folder(market_dir) / f"{period}.parquet"


# ---------------------------------------------------------------------- parsing


def _has_header(first_line: str) -> bool:
    token = first_line.split(",", 1)[0].strip().strip('"')
    return not token.replace(".", "", 1).lstrip("-").isdigit()


def _epoch_unit(values: pd.Series) -> str:
    """Milliseconds or microseconds (or seconds), judged from the magnitude of the values."""
    top = float(pd.to_numeric(values, errors="coerce").abs().max())
    if top >= 1e17:
        return "ns"
    if top >= 1e14:
        return "us"
    if top >= 1e11:
        return "ms"
    return "s"


def _epoch(values: pd.Series, *, precision: str = "ms") -> pd.Series:
    unit = _epoch_unit(values)
    stamps = pd.to_datetime(pd.to_numeric(values), unit=unit, utc=True)
    return stamps.astype(f"datetime64[{precision}, UTC]")


def _read_csv(text: str, names: tuple[str, ...]) -> pd.DataFrame:
    first_line = text.split("\n", 1)[0]
    header = _has_header(first_line)
    frame = pd.read_csv(io.StringIO(text), header=0 if header else None, dtype=str)
    if header:
        frame.columns = [str(c).strip() for c in frame.columns]
    else:
        if frame.shape[1] != len(names):
            raise ValueError(f"expected {len(names)} columns, found {frame.shape[1]}")
        frame.columns = list(names)
    return frame


def parse_csv(dataset: ArchiveDataset, text: str) -> pd.DataFrame:
    """One archive CSV to a typed frame, sorted and without duplicate times."""
    if dataset.dataset == "klines":
        frame = _read_csv(text, KLINE_NAMES)
        frame = frame[[c for c in KLINE_NAMES if c != "ignore"]].copy()
        frame["open_time"] = _epoch(frame["open_time"])
        frame["close_time"] = _epoch(frame["close_time"])
        for column in ("open", "high", "low", "close", "volume", "quote_volume",
                       "taker_buy_volume", "taker_buy_quote_volume"):
            frame[column] = pd.to_numeric(frame[column]).astype("float64")
        frame["count"] = pd.to_numeric(frame["count"]).astype("int64")
    elif dataset.dataset == "fundingRate":
        frame = _read_csv(text, FUNDING_NAMES)
        frame = frame[list(FUNDING_NAMES)].copy()
        frame["calc_time"] = _epoch(frame["calc_time"])
        frame["funding_interval_hours"] = pd.to_numeric(frame["funding_interval_hours"]).astype("float64")
        frame["last_funding_rate"] = pd.to_numeric(frame["last_funding_rate"]).astype("float64")
    elif dataset.dataset == "metrics":
        frame = _read_csv(text, METRICS_NAMES)
        frame = frame[[c for c in METRICS_NAMES if c != "symbol"]].copy()
        frame["create_time"] = pd.to_datetime(frame["create_time"], utc=True).astype(
            "datetime64[ms, UTC]"
        )
        for column in METRICS_NAMES[2:]:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    else:  # aggTrades
        names = SPOT_AGG_NAMES if dataset.market == "spot" else UM_AGG_NAMES
        frame = _read_csv(text, names)
        frame = frame[list(names)].copy()
        frame["transact_time"] = _epoch(frame["transact_time"], precision="us")
        for column in ("agg_trade_id", "first_trade_id", "last_trade_id"):
            frame[column] = pd.to_numeric(frame[column]).astype("int64")
        for column in ("price", "quantity"):
            frame[column] = pd.to_numeric(frame[column]).astype("float64")
        for column in ("is_buyer_maker", "is_best_match"):
            if column in frame.columns:
                frame[column] = frame[column].str.strip().str.lower().map({"true": True, "false": False})
        if "is_best_match" not in frame.columns:
            frame["is_best_match"] = pd.NA
    time_col = dataset.time_column
    return frame.drop_duplicates(time_col if dataset.dataset != "aggTrades" else "agg_trade_id") \
        .sort_values(time_col).reset_index(drop=True)


def parse_zip(dataset: ArchiveDataset, data: bytes | Path) -> pd.DataFrame:
    source = io.BytesIO(data) if isinstance(data, bytes) else data
    with zipfile.ZipFile(source) as archive:
        members = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"expected one CSV in the zip, found {members}")
        text = archive.read(members[0]).decode("utf-8-sig")
    return parse_csv(dataset, text)


# --------------------------------------------------------------------- download


class ArchiveDownloader:
    def __init__(
        self,
        http_factory: Callable[[], object],
        market_dir: Path,
        *,
        download_url: str = DEFAULT_DOWNLOAD_URL,
        list_url: str = DEFAULT_LIST_URL,
        workers: int = 4,
        cache_dir: Path | None = None,
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        self._factory = http_factory
        self._local = threading.local()
        self.market_dir = Path(market_dir)
        self.cache_dir = Path(cache_dir) if cache_dir else self.market_dir / ".download"
        self.download_url = download_url.rstrip("/")
        self.list_url = list_url.rstrip("/")
        self.workers = max(1, workers)
        self._now = now

    @property
    def http(self):
        client = getattr(self._local, "client", None)
        if client is None:
            client = self._factory()
            self._local.client = client
        return client

    def sync(
        self,
        dataset: ArchiveDataset,
        *,
        start: date | None = None,
        end: date | None = None,
        verify: bool = False,
    ) -> DownloadReport:
        """Bring one dataset up to date. Safe to re-run: present files are skipped."""
        report = DownloadReport(dataset.describe())
        today = self._now().date()
        start = start or _month_start(dataset.start) or date(2017, 1, 1)
        end = min(end or today, today - timedelta(days=1))
        # metrics exist only as daily files; aggTrades months are too big to parse in memory.
        monthly = [] if dataset.dataset in ("metrics", "aggTrades") else list_files(
            self.http, self.list_url, dataset.prefix("monthly"))
        daily = [] if dataset.dataset == "fundingRate" else list_files(
            self.http, self.list_url, dataset.prefix("daily"))
        wanted = plan(dataset, monthly, daily, start=start, end=end)
        todo = []
        for remote in wanted:
            path = target_path(dataset, self.market_dir, remote.period)
            covered = target_path(dataset, self.market_dir, remote.period[:7])
            if not remote.monthly and covered.is_file():
                report.skipped += 1  # already merged into its month
            elif path.is_file() and not (verify and self._changed(remote, path, report)):
                report.skipped += 1
            else:
                todo.append(remote)
        report.planned = len(todo)
        logger.info("%s: %d file(s) to fetch, %d present", dataset.describe(), len(todo), report.skipped)
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(self._fetch_one, dataset, remote): remote for remote in todo}
            for done, future in enumerate(as_completed(futures), 1):
                remote = futures[future]
                try:
                    report.rows += future.result()
                    report.downloaded += 1
                except Exception as exc:  # one bad file must not stop the rest
                    logger.warning("%s: %s", remote.key, exc)
                    report.failed.append(remote.name)
                if done % 50 == 0:
                    logger.info("%s: %d/%d", dataset.describe(), done, len(todo))
        self._tidy(dataset, report, today)
        return report

    def _changed(self, remote: RemoteFile, path: Path, report: DownloadReport) -> bool:
        """Whether a present file differs from the archive's; a CHECKSUM that cannot be
        read leaves the file as it is (noted in the report) instead of stopping the run."""
        try:
            expected = self._checksum(remote)
        except Exception as exc:
            logger.warning("%s: cannot verify: %s", remote.key, exc)
            report.unverified.append(remote.name)
            return False
        return read_metadata(path).get("sha256") != expected

    def _checksum(self, remote: RemoteFile) -> str:
        response = self.http.get(f"{self.download_url}/{remote.key}.CHECKSUM")
        if response.status != 200:
            raise FetchError(f"CHECKSUM: HTTP {response.status}", http_status=response.status)
        return response.content.decode("ascii", "replace").split()[0].strip().lower()

    def _fetch_one(self, dataset: ArchiveDataset, remote: RemoteFile) -> int:
        url = f"{self.download_url}/{remote.key}"
        expected = self._checksum(remote)
        local = self.cache_dir / remote.key
        try:
            status, actual = self.http.download(url, local)
            if status != 200:
                raise FetchError(f"HTTP {status}", http_status=status)
            if actual != expected:
                raise FetchError(f"checksum mismatch: expected {expected}, got {actual}")
            frame = parse_zip(dataset, local)
        finally:
            local.unlink(missing_ok=True)
        write_parquet(
            target_path(dataset, self.market_dir, remote.period),
            frame,
            {
                "source_url": url, "sha256": actual, "rows": len(frame),
                "parser_version": PARSER_VERSION, "dataset": dataset.describe(),
                "fetched_at": self._now().isoformat(),
            },
        )
        return len(frame)

    def _tidy(self, dataset: ArchiveDataset, report: DownloadReport, today: date) -> None:
        """Drop daily files a monthly file now covers; merge finished months of daily data."""
        folder = dataset.series.folder(self.market_dir)
        if not folder.is_dir():
            return
        months = {p.stem for p in folder.glob("????-??.parquet")}
        dailies: dict[str, list[Path]] = {}
        for path in folder.glob("????-??-??.parquet"):
            dailies.setdefault(path.stem[:7], []).append(path)
        current_month = today.strftime("%Y-%m")
        for month, paths in sorted(dailies.items()):
            if month in months:
                for path in paths:
                    path.unlink()
                continue
            if month >= current_month or dataset.dataset != "metrics":
                continue
            # Daily-only data of a finished month: merge once every day is present.
            first = date.fromisoformat(month + "-01")
            days_in_month = (_next_month(first) - first).days
            if len(paths) < days_in_month:
                continue
            frame = pd.concat([pd.read_parquet(p) for p in sorted(paths)], ignore_index=True)
            frame = frame.drop_duplicates(dataset.time_column).sort_values(dataset.time_column)
            write_parquet(
                folder / f"{month}.parquet",
                frame,
                {"merged_from_daily": len(paths), "rows": len(frame), "dataset": dataset.describe(),
                 "parser_version": PARSER_VERSION},
            )
            for path in paths:
                path.unlink()
            report.merged_months.append(month)


def _month_start(text: str | None) -> date | None:
    if not text:
        return None
    return date.fromisoformat(text + "-01") if len(text) == 7 else date.fromisoformat(text)


def _next_month(day: date) -> date:
    return date(day.year + (day.month == 12), day.month % 12 + 1, 1)


def archive_settings(settings) -> tuple[str, str]:
    """(download address, listing address) from settings.yaml."""
    download = settings.get("market.binance_archive_url", DEFAULT_DOWNLOAD_URL)
    listing = settings.get("market.binance_archive_list_url", DEFAULT_LIST_URL)
    return download, listing


def configured_datasets(settings, only: list[str] | None = None) -> list[ArchiveDataset]:
    found = [ArchiveDataset.from_dict(raw) for raw in settings.get("market.archive_datasets", [])]
    if only:
        wanted = {name.lower() for name in only}
        found = [d for d in found if d.describe().lower() in wanted or d.dataset.lower() in wanted]
    return found


__all__ = [
    "ArchiveDataset", "ArchiveDownloader", "DownloadReport", "RemoteFile", "archive_settings",
    "configured_datasets", "list_files", "parse_csv", "parse_zip", "plan", "target_path",
]
