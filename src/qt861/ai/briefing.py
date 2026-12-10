"""The daily Chinese briefing, written after each live daily synthesis.

One Markdown file per instrument and day, ``<data>/briefings/<CODE>/<YYYY-MM-DD>.md``,
plus ``latest.md`` next to it. Everything in it comes from what the decision saw (the
synthesis context) and what it produced (the outcome), so the briefing never shows
information the frozen signal did not have. ``briefing.copy_to`` in settings.yaml copies
the file to more folders, for example a synced folder on the always-on machine.
"""

from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..clock import from_iso, utc_now
from .cluster import Event, importance
from .schemas import STATE_SECTIONS
from .threads import NO_THREAD

logger = logging.getLogger(__name__)

HORIZONS = ("1d", "1w", "1m")
HORIZON_NAMES = {"1d": "1 天", "1w": "1 周", "1m": "1 个月"}
SECTION_NAMES = {
    "summary": "总述", "macro": "宏观", "flows_positioning": "资金与持仓", "narratives": "叙事",
    "risks": "风险", "levels_catalysts": "关键价位与催化剂", "open_questions": "待解问题",
}
REGIME_NAMES = {"macro": "宏观主导", "narrative": "叙事主导", "leverage": "杠杆主导", "calm": "平静"}
STATUS_NAMES = {"active": "活跃", "cooling": "降温", "closed": "已结束"}
BETTER_NAMES = {"rolling": "滚动版", "rebuild": "重建版", "unclear": "不确定"}
FRED_NAMES = {
    "DFF": "联邦基金有效利率（%）", "DGS10": "美国 10 年期国债收益率（%）",
    "DFII10": "10 年期实际收益率（%）", "T10YIE": "10 年期盈亏平衡通胀（%）",
    "DTWEXBGS": "美元广义贸易加权指数", "WALCL": "美联储总资产（百万美元）",
    "RRPONTSYD": "隔夜逆回购（十亿美元）", "CPIAUCSL": "CPI 指数", "PAYEMS": "非农就业（千人）",
    "UNRATE": "失业率（%）", "M2SL": "M2（十亿美元）",
}
MAX_EVENTS = 12
DISCLAIMER = "本简报由研究系统自动生成，信号已冻结写入信号表；仅供研究参考，不构成投资建议。"


# ------------------------------------------------------------------ formatting


def _num(value, digits: int = 2, signed: bool = False) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:  # NaN
        return "—"
    return f"{number:+.{digits}f}" if signed else f"{number:.{digits}f}"


def _pct(value) -> str:
    return "—" if value is None else f"{float(value):+.2f}%"


def _big(value) -> str:
    if value is None:
        return "—"
    number = float(value)
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(number) >= size:
            return f"{number / size:,.2f}{unit}"
    return f"{number:,.0f}"


def bias_label(value: float | None) -> str:
    if value is None:
        return "—"
    size = abs(value)
    if size < 0.1:
        return "中性"
    side = "多" if value > 0 else "空"
    if size < 0.3:
        return f"略偏{side}"
    if size < 0.6:
        return f"偏{side}"
    return f"明显偏{side}"


def _arrow(direction: float) -> str:
    if direction > 0.15:
        return "▲"
    if direction < -0.15:
        return "▼"
    return "●"


def _zone(name: str | None) -> ZoneInfo | None:
    if not name or str(name).upper() == "UTC":
        return None
    try:
        return ZoneInfo(str(name))
    except (ZoneInfoNotFoundError, ValueError):
        logger.warning("briefing.timezone %r is not a known time zone; showing UTC only", name)
        return None


def _when(moment: datetime, zone: ZoneInfo | None) -> str:
    text = f"{moment:%Y-%m-%d %H:%M} UTC"
    if zone is not None:
        text += f"（{moment.astimezone(zone):%m-%d %H:%M} {zone.key}）"
    return text


def _short_time(text: str | None) -> str:
    if not text:
        return "—"
    try:
        return f"{from_iso(str(text)):%m-%d %H:%M}"
    except ValueError:
        return str(text)[:16]


def _clean(text) -> str:
    """One line, safe inside a Markdown table."""
    return " ".join(str(text or "").split()).replace("|", "/")


# --------------------------------------------------------------------- sections


def _signals_section(outcome, context, bottom_up: dict | None) -> list[str]:
    s = outcome.signals
    previous = context.previous_signals or {}
    lines = [
        "| 周期 | 倾向（-1 看空 … +1 看多） | 置信度 | 较上次 | 采样分歧 |",
        "|---|---|---|---|---|",
    ]
    for h in HORIZONS:
        bias = s.get(f"bias_{h}")
        before = (previous.get(h) or {}).get("bias")
        change = _num(bias - before, signed=True) if bias is not None and before is not None else "—"
        lines.append(f"| {HORIZON_NAMES[h]} | {_num(bias, signed=True)} {bias_label(bias)} | "
                     f"{_num(s.get(f'conviction_{h}'))} | {change} | {_num(s.get(f'bias_{h}_spread'))} |")
    lines.append("")
    regime = REGIME_NAMES.get(s.get("regime") or "", s.get("regime") or "—")
    lines.append(f"市场状态：{regime}｜事件风险 {_num(s.get('event_risk'))}｜新意 {_num(s.get('novelty'))}｜"
                 f"观点分歧 {_num(s.get('dispersion'))}｜新闻关注度 z {_num(context.attention_z, signed=True)}")
    if bottom_up and bottom_up.get("events_used") is not None:
        parts = [f"{HORIZON_NAMES[h]} {_num(bottom_up[h]['score'], signed=True)}（置信 {_num(bottom_up[h]['conviction'])}）"
                 for h in HORIZONS if h in bottom_up]
        lines.append("")
        lines.append(f"代码打分（自下而上，逐条新闻加权求和，用来对照，不是模型判断）：{'｜'.join(parts)}；"
                     f"用到 {bottom_up['events_used']} 个事件")
    rationale = str(outcome.main.get("rationale") or "").strip()
    if rationale:
        lines += ["", f"**理由**　{rationale}"]
    return lines


def _changes_section(outcome) -> list[str]:
    if not outcome.state.changelog:
        return ["全局状态本次没有改动。"]
    lines = []
    for entry in outcome.state.changelog:
        name = SECTION_NAMES.get(entry.get("section"), entry.get("section"))
        evidence = entry.get("evidence_event_ids") or []
        tail = f"（依据事件 {', '.join(evidence[:5])}）" if evidence else ""
        lines.append(f"- **{name}**：{_clean(entry.get('reason')) or '（未写原因）'}{tail}")
    return lines


def _threads_section(context) -> list[str]:
    threads = context.threads or []
    if not threads:
        return ["还没有叙事线。"]
    lines = ["| 叙事线 | 范围 | 状态 | 立场 | 权重 | 热度 | 立场变化 |", "|---|---|---|---|---|---|---|"]
    for t in threads:
        before = t.get("stance_before")
        change = _num(t["stance"] - before, signed=True) if before is not None else "新"
        scope = "宏观" if t.get("scope") == "macro" else t.get("scope")
        lines.append(f"| {_clean(t.get('title'))} | {scope} | {STATUS_NAMES.get(t.get('status'), t.get('status'))} | "
                     f"{_num(t.get('stance'), signed=True)} | {_num(t.get('weight'))} | {_num(t.get('heat'))} | {change} |")
    changed = [t for t in threads if t.get("changed_since_last_run") and t.get("summary")]
    if changed:
        lines.append("")
        lines.append("本期有更新的叙事线：")
        for t in changed[:8]:
            lines.append(f"- **{_clean(t.get('title'))}**：{_clean(t.get('summary'))}")
    return lines


def _events_section(events: Sequence[Event], source_weights: dict | None, links: dict) -> list[str]:
    if not events:
        return ["本期没有与本品种相关的新事件。"]
    summaries = sorted((e.summary(source_weights) for e in events), key=importance, reverse=True)
    lines = []
    for index, s in enumerate(summaries[:MAX_EVENTS], 1):
        thread = f" · 叙事线 {s['thread_key']}" if s.get("thread_key") not in (None, "", NO_THREAD) else ""
        refs = " ".join(f"[{_clean(name)}]({url})" for name, url in links.get(s["event_id"], []))
        lines.append(
            f"{index}. {_short_time(s['first_available_at'])} {_arrow(s['direction'])} {_num(s['direction'], signed=True)} "
            f"强度 {_num(s['strength'], 1)} · {_clean(s['title'])}（{s['n_sources']} 个来源{thread}）{(' ' + refs) if refs else ''}"
        )
    if len(summaries) > MAX_EVENTS:
        lines.append(f"\n另有 {len(summaries) - MAX_EVENTS} 个次要事件未列出。")
    return lines


def _market_section(market: dict) -> list[str]:
    if not market or market.get("price") is None:
        return ["没有可用的行情数据（决策时间之前没有已收盘的交易所 K 线，请检查行情同步）。"]
    r = market.get("return_pct") or {}
    vol = market.get("realized_vol_annual_pct") or {}
    rng = market.get("range_position") or {}
    lines = [
        f"- 价格 {_num(market['price'])}（数据延迟 {_num(market.get('price_age_minutes'), 0)} 分钟）；"
        f"涨跌 4 小时 {_pct(r.get('4h'))}，1 天 {_pct(r.get('1d'))}，1 周 {_pct(r.get('1w'))}，1 个月 {_pct(r.get('1m'))}",
        f"- 已实现波动率（年化）1 天 {_num(vol.get('1d'))}%，1 周 {_num(vol.get('1w'))}%；"
        f"区间位置 1 周 {_num(rng.get('1w'))}、1 个月 {_num(rng.get('1m'))}（0 为区间底，1 为区间顶）",
    ]
    volume = market.get("volume") or {}
    if volume:
        lines.append(f"- 24 小时成交额 {_big(volume.get('quote_volume_24h'))} USDT，较 30 天 z = "
                     f"{_num(volume.get('volume_z_vs_30d'), signed=True)}；主动买入占比 {_num(volume.get('taker_buy_share_24h'), 3)}")
    d = market.get("derivatives") or {}
    if "funding_rate" in d:
        lines.append(f"- 资金费率 {_num(d['funding_rate'], 6)}（年化 {_num(d.get('funding_annual_pct'))}%，"
                     f"7 天均值 {_num(d.get('funding_7d_mean'), 6)}）")
    if d.get("funding_note"):
        lines.append(f"- 资金费率数据过旧，未使用：{d['funding_note']}")
    if "open_interest_usd" in d:
        oi = d.get("open_interest_change_pct") or {}
        lines.append(f"- 未平仓合约 {_big(d['open_interest_usd'])} USD，1 天 {_pct(oi.get('1d'))}，1 周 {_pct(oi.get('1w'))}；"
                     f"大户多空比 账户 {_num(d.get('top_trader_long_short_accounts'))} / 持仓 "
                     f"{_num(d.get('top_trader_long_short_positions'))}；全市场 {_num(d.get('all_accounts_long_short'))}；"
                     f"主动买卖比 {_num(d.get('taker_buy_sell_ratio'))}")
    extra = []
    if "perp_premium_bps" in d:
        extra.append(f"永续溢价 {_num(d['perp_premium_bps'], 1, signed=True)} 基点")
    if "dvol" in d:
        extra.append(f"DVOL 隐含波动率 {_num(d['dvol'])}（1 周变化 {_num(d.get('dvol_change_1w'), signed=True)}）")
    if extra:
        lines.append("- " + "；".join(extra))
    refs = market.get("usd_reference") or {}
    if refs:
        parts = [f"{name} {_num(v.get('price'))}（USDT 基差 {_num(v.get('usdt_basis_bps'), 1, signed=True)} 基点）"
                 for name, v in refs.items()]
        lines.append("- 美元报价参考：" + "；".join(parts))
    return lines


def _macro_section(macro: dict, zone: ZoneInfo | None) -> list[str]:
    lines: list[str] = []
    fred = macro.get("fred") or {}
    for series_id in ("DFF", "DGS10", "DFII10", "T10YIE", "DTWEXBGS"):
        row = fred.get(series_id)
        if row:
            lines.append(f"- {FRED_NAMES.get(series_id, series_id)} {_num(row.get('value'))}"
                         f"（较一个月前 {_num(row.get('change_vs_month_earlier'), signed=True)}，"
                         f"数据日 {row.get('observation_date')}）")
    upcoming = macro.get("calendar_next_72h") or []
    if upcoming:
        lines.append("")
        lines.append("未来 72 小时的数据和事件：")
        for row in upcoming[:10]:
            when = _short_time(row.get("time_utc"))
            lines.append(f"- {when} UTC · {row.get('currency') or ''} · {_clean(row.get('event'))}"
                         f"（预期 {row.get('forecast') if row.get('forecast') is not None else '—'}，"
                         f"前值 {row.get('previous') if row.get('previous') is not None else '—'}）")
    released = macro.get("calendar_last_48h") or []
    if released:
        lines.append("")
        lines.append("过去 48 小时公布：")
        for row in released[-10:]:
            lines.append(f"- {_short_time(row.get('time_utc'))} UTC · {_clean(row.get('event'))}：实际 "
                         f"{row.get('actual') if row.get('actual') is not None else '—'}，预期 "
                         f"{row.get('forecast') if row.get('forecast') is not None else '—'}，意外 "
                         f"{row.get('surprise') if row.get('surprise') is not None else '—'}")
    cftc = macro.get("cftc_latest")
    if cftc:
        lines.append("")
        lines.append(f"CFTC 持仓报告：报告日 {cftc.get('report_date')}，{_short_time(cftc.get('released_at'))} UTC 公布。")
    return lines or ["没有宏观数据（FRED、日历和 CFTC 都还没有导入）。"]


def _state_section(outcome) -> list[str]:
    lines = []
    for section in STATE_SECTIONS:
        if section == "summary":
            continue
        text = str(outcome.state.state.get(section) or "").strip()
        lines += [f"### {SECTION_NAMES[section]}", "", text or "（空）", ""]
    return lines


def _rebuild_section(rebuild: dict) -> list[str]:
    lines = ["每周一次，模型只看叙事线和数据，从头重写全局状态，再和滚动更新的版本对照，检查是否积累了偏差。", ""]
    divergences = rebuild.get("divergences") or []
    if not divergences:
        return lines + ["没有发现明显偏差。"]
    for d in divergences:
        name = SECTION_NAMES.get(d.get("section"), d.get("section"))
        better = BETTER_NAMES.get(d.get("which_is_better_supported"), "不确定")
        lines.append(f"- **{name}**：滚动版认为「{_clean(d.get('rolling_says'))}」；重建版认为"
                     f"「{_clean(d.get('rebuild_says'))}」；更有依据：{better}")
    return lines


# ------------------------------------------------------------------------ render


def render_briefing(*, instrument, as_of: datetime, outcome, context, bottom_up: dict | None = None,
                    rebuild: dict | None = None, events: Sequence[Event] = (), source_weights: dict | None = None,
                    links: dict | None = None, spend_24h: float | None = None, timezone: str | None = None,
                    cost_usd: float | None = None) -> str:
    """``cost_usd`` is the whole decision's cost (threads, synthesis, samples, rebuild); without
    it the line shows the synthesis alone."""
    zone = _zone(timezone)
    name = (instrument.raw or {}).get("name_zh") or instrument.name
    summary = str(outcome.state.state.get("summary") or "").strip()
    window = f"{_when(context.window_start, zone)} 以来" if context.window_start else "本期"
    lines = [
        f"# {name}（{instrument.code}）每日研判 · {as_of:%Y-%m-%d}",
        "",
        f"截至 {_when(as_of, zone)}。{DISCLAIMER}",
        "",
        "## 结论",
        "",
        summary or "（模型本次没有写总述。）",
        "",
        *_signals_section(outcome, context, bottom_up),
        "",
        "## 本次对全局状态的改动",
        "",
        *_changes_section(outcome),
        "",
        "## 叙事线",
        "",
        *_threads_section(context),
        "",
        f"## 重要事件（{window}）",
        "",
        *_events_section(events, source_weights, links or {}),
        "",
        "## 行情与衍生品",
        "",
        *_market_section(context.market or {}),
        "",
        "## 宏观与日历",
        "",
        *_macro_section(context.macro or {}, zone),
        "",
    ]
    watch = [str(w).strip() for w in outcome.main.get("watch_next") or [] if str(w).strip()]
    if watch:
        lines += ["## 接下来关注", "", *[f"- {_clean(w)}" for w in watch], ""]
    lines += [f"## 全局状态全文（第 {outcome.state.version} 版）", "", *_state_section(outcome)]
    if rebuild is not None:
        lines += ["## 每周重建对照", "", *_rebuild_section(rebuild), ""]
    served = sorted(set(outcome.served_models))
    lines += [
        "## 运行信息",
        "",
        f"- 模型 {', '.join(served)}，信号取 {len(outcome.samples)} 次采样的中位数；提示词版本 {outcome.prompt_version}",
        f"- 本次 AI 费用 {outcome.cost_usd if cost_usd is None else cost_usd:.3f} 美元" + (f"；过去 24 小时合计 {spend_24h:.2f} 美元" if spend_24h is not None else ""),
        "",
    ]
    return "\n".join(lines)


def _links(news, events: Sequence[Event], per_event: int = 2) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, str]]] = {}
    for event in events:
        found = []
        for member in sorted(event.current(), key=lambda m: (-m.cred, m.id)):
            version = news.get_version(member.id)
            if version is not None and version.url:
                found.append((member.src, version.url))
            if len(found) >= per_event:
                break
        if found:
            out[event.event_id] = found
    return out


def _write_text(path: Path, text: str) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def write_briefing(briefings_dir: Path, *, instrument, as_of: datetime, outcome, context, research, run_label: str,
                   bottom_up: dict | None = None, rebuild: dict | None = None, news=None,
                   events: Sequence[Event] = (), source_weights: dict | None = None,
                   now: Callable[[], datetime] = utc_now, timezone: str | None = None,
                   copy_to: Sequence[str] = (), cost_usd: float | None = None) -> Path:
    spend = research.spend(since=as_of - timedelta(days=1), run_label=run_label)
    text = render_briefing(
        instrument=instrument, as_of=as_of, outcome=outcome, context=context, bottom_up=bottom_up,
        rebuild=rebuild, events=events, source_weights=source_weights,
        links=_links(news, events) if news is not None else {},
        spend_24h=sum(v.get("cost") or 0.0 for v in spend.values()), timezone=timezone, cost_usd=cost_usd,
    )
    folder = Path(briefings_dir) / instrument.code
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{as_of:%Y-%m-%d}.md"
    _write_text(path, text)
    _write_text(folder / "latest.md", text)
    for target in copy_to or ():
        try:
            destination = Path(target) / instrument.code
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination / path.name)
        except OSError as exc:
            logger.warning("copying the briefing to %s failed: %s", target, exc)
    return path
