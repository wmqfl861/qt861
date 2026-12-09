"""Evaluate a signal table against exchange prices and write the Chinese report.

``evaluate`` returns a JSON-ready dict; ``render_report`` turns it into Markdown. The
gate of stage 4 (plan: "资讯信号相对价格基准有增量") is read from the held-out period:
the score must keep a positive rank-regression coefficient with a Newey-West t of at
least 2 after momentum and funding are in the regression.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..clock import to_iso
from . import metrics
from .returns import REGIME_NAMES, RETURN_HORIZONS, PriceHistory

MAIN_PAIRS = (("1d", "4h"), ("1d", "1d"), ("1w", "1w"), ("1m", "1m"))
GATE_PAIRS = (("1d", "1d"), ("1w", "1w"))
GATE_T = 2.0
EVENT_OFFSETS = {
    "before_1d": -timedelta(days=1), "before_4h": -timedelta(hours=4),
    "after_1h": timedelta(hours=1), "after_4h": timedelta(hours=4), "after_12h": timedelta(hours=12),
    "after_1d": timedelta(days=1), "after_3d": timedelta(days=3), "after_1w": timedelta(days=7),
}
KIND_NAMES = {"rolling": "4 小时滚动研判", "daily": "每日深度研判", "bottom_up": "代码打分（自下而上）",
              "blend": "合成信号"}
SEGMENT_NAMES = {"all": "全部", "tuning": "调参期", "holdout": "留出期", "before_cutoff": "模型训练截止前（可能有记忆）",
                 "after_cutoff": "模型训练截止后（干净）"}


def signal_frame(rows: Sequence) -> pd.DataFrame:
    """One row per run: decision time, kind, and score and conviction per horizon."""
    runs: dict[str, dict] = {}
    for row in rows:
        record = runs.setdefault(row.run_id, {
            "as_of": row.as_of, "kind": row.kind, "model_id": row.model_id, "prompt_version": row.prompt_version,
            "model_regime": row.regime, "event_risk": row.event_risk, "created_at": row.created_at,
        })
        record[f"score_{row.horizon}"] = row.score
        record[f"conv_{row.horizon}"] = row.conviction
    if not runs:
        return pd.DataFrame(columns=["as_of", "kind"])
    frame = pd.DataFrame(list(runs.values())).sort_values(["kind", "as_of", "created_at"])
    # Several runs for one decision (another prompt version): keep the newest.
    return frame.drop_duplicates(["kind", "as_of"], keep="last").reset_index(drop=True)


def _segments(times: pd.Series, holdout_start: datetime, cutoff: date | None) -> dict[str, np.ndarray]:
    t = pd.to_datetime(times, utc=True)
    out = {"all": np.ones(len(t), dtype=bool),
           "tuning": (t < pd.Timestamp(holdout_start)).to_numpy(),
           "holdout": (t >= pd.Timestamp(holdout_start)).to_numpy()}
    if cutoff is not None:
        edge = pd.Timestamp(cutoff, tz="UTC") + pd.Timedelta(days=1)
        before = (t < edge).to_numpy()
        if before.any() and (~before).any():
            out["before_cutoff"] = before
            out["after_cutoff"] = ~before
    return out


def evaluate_kind(frame: pd.DataFrame, prices: PriceHistory, *, entry_delay: timedelta, holdout_start: datetime,
                  cost_bps: float, cutoff: date | None = None, event_threshold: float = 0.3) -> dict:
    frame = frame.sort_values("as_of").reset_index(drop=True)
    times = list(frame["as_of"])
    forward = prices.forward_returns(times, entry_delay=entry_delay)
    base = prices.baselines(times)
    data = pd.concat([frame, forward, base], axis=1)
    data["market_regime"] = prices.regimes(times).to_numpy()
    paths = prices.path_returns(times, EVENT_OFFSETS, entry_delay=entry_delay)
    steps = pd.to_datetime(data["as_of"], utc=True).diff().dropna()
    step = steps.median().to_pytimedelta() if len(steps) else timedelta(days=1)
    out: dict = {"decisions": len(data), "step_hours": round(step.total_seconds() / 3600, 2),
                 "first": to_iso(times[0]) if times else None, "last": to_iso(times[-1]) if times else None,
                 "with_returns": int(np.isfinite(data["ret_1d"]).sum()), "segments": {}}
    baseline_cols = ["mom_1d", "mom_1w", "mom_1m", "funding"]
    for name, mask in _segments(data["as_of"], holdout_start, cutoff).items():
        part = data[mask].reset_index(drop=True)
        if len(part) < metrics.MIN_OBS:
            out["segments"][name] = {"decisions": len(part), "too_few": True}
            continue
        seg: dict = {"decisions": len(part), "first": to_iso(part["as_of"].iloc[0]),
                     "last": to_iso(part["as_of"].iloc[-1])}
        ic = {}
        for h in ("1d", "1w", "1m"):
            column = f"score_{h}"
            if column not in part:
                continue
            for r, horizon in RETURN_HORIZONS.items():
                ic[f"{h}|{r}"] = metrics.rank_ic(part[column], part[f"ret_{r}"], metrics.lags_for(horizon, step))
        seg["rank_ic"] = ic
        seg["stability"], seg["hit_rates"], seg["incremental"] = {}, {}, {}
        for h, r in MAIN_PAIRS:
            column = f"score_{h}"
            if column not in part:
                continue
            key = f"{h}|{r}"
            seg["stability"][key] = metrics.ic_stability(metrics.ic_by_month(part["as_of"], part[column],
                                                                              part[f"ret_{r}"]))
            seg["hit_rates"][key] = metrics.hit_rates(part[column], part[f"ret_{r}"], part["market_regime"])
            seg["incremental"][key] = metrics.incremental(part[f"ret_{r}"], part[column], part[baseline_cols],
                                                          metrics.lags_for(RETURN_HORIZONS[r], step))
        if "score_1d" in part:
            seg["event_study"] = metrics.event_study(part["as_of"], part["score_1d"], paths[mask].reset_index(drop=True),
                                                     threshold=event_threshold)
            seg["strategy"] = {
                "signal_1d": metrics.strategy(part["as_of"], part["score_1d"], part["entry_price"], cost_bps=cost_bps),
                "buy_and_hold": metrics.strategy(part["as_of"], np.ones(len(part)), part["entry_price"],
                                                 cost_bps=cost_bps),
                "momentum_1w": metrics.strategy(part["as_of"], np.sign(part["mom_1w"].fillna(0)), part["entry_price"],
                                                cost_bps=cost_bps),
            }
        out["segments"][name] = seg
    out["gate"] = gate(out)
    return out


def gate(result: dict) -> dict:
    """Stage-4 gate on the held-out period (or everything, if it is too short)."""
    segment = result["segments"].get("holdout") or {}
    used = "holdout"
    if segment.get("too_few") or not segment:
        segment, used = result["segments"].get("all") or {}, "all"
    checks = []
    for h, r in GATE_PAIRS:
        inc = (segment.get("incremental") or {}).get(f"{h}|{r}") or {}
        t, coef = inc.get("t_score"), inc.get("coef_score")
        checks.append({"pair": f"{h}|{r}", "t": t, "coef": coef, "n": inc.get("n"),
                       "passed": bool(t is not None and coef is not None and coef > 0 and t >= GATE_T)})
    return {"segment": used, "passed": any(c["passed"] for c in checks), "checks": checks,
            "rule": f"留出期内，加入动量和资金费率后，信号的秩回归系数为正且 Newey-West t ≥ {GATE_T}"}


def evaluate(rows: Sequence, prices: PriceHistory, *, entry_delay: timedelta = timedelta(minutes=5),
             holdout_start: datetime | None = None, holdout_share: float = 0.25, cost: dict | None = None,
             cutoff: date | None = None, kinds: Sequence[str] | None = None) -> dict:
    frame = signal_frame(rows)
    if frame.empty:
        return {"kinds": {}, "note": "no signal rows"}
    times = pd.to_datetime(frame["as_of"], utc=True)
    if holdout_start is None:
        span = times.max() - times.min()
        holdout_start = (times.min() + span * (1 - holdout_share)).to_pydatetime()
    cost = cost or {"cost_bps_per_side": 5.0, "source": "default"}
    result = {"holdout_start": to_iso(holdout_start), "entry_delay_minutes": entry_delay.total_seconds() / 60,
              "cost": cost, "cutoff": cutoff.isoformat() if cutoff else None, "kinds": {}}
    first, last = prices.coverage()
    result["prices"] = {"first": to_iso(first) if first else None, "last": to_iso(last) if last else None}
    for kind, part in frame.groupby("kind"):
        if kinds and kind not in kinds:
            continue
        result["kinds"][kind] = evaluate_kind(part, prices, entry_delay=entry_delay, holdout_start=holdout_start,
                                              cost_bps=float(cost.get("cost_bps_per_side", 5.0)), cutoff=cutoff)
        result["kinds"][kind]["models"] = sorted(set(part["model_id"]))
        result["kinds"][kind]["prompt_versions"] = sorted(set(part["prompt_version"]))
    return result


# ------------------------------------------------------------------------ report


def _f(value, digits: int = 2, signed: bool = False) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _ic_table(seg: dict) -> list[str]:
    lines = ["| 信号周期 | 未来 4 小时 | 未来 1 天 | 未来 1 周 | 未来 1 个月 |", "|---|---|---|---|---|"]
    for h in ("1d", "1w", "1m"):
        cells = []
        for r in ("4h", "1d", "1w", "1m"):
            ic = seg["rank_ic"].get(f"{h}|{r}")
            cells.append("—" if not ic or ic["ic"] is None else f"{ic['ic']:+.3f}（t {_f(ic['t'])}）")
        lines.append(f"| {h} | " + " | ".join(cells) + " |")
    return lines


def _pair_name(key: str) -> str:
    h, r = key.split("|")
    return f"{h} 信号 → 未来 {r}"


def _segment_section(name: str, seg: dict) -> list[str]:
    lines = [f"#### {SEGMENT_NAMES.get(name, name)}（{seg['decisions']} 次决策，{seg['first'][:10]} 至 {seg['last'][:10]}）", ""]
    lines += ["秩相关系数（rank IC，括号内为 Newey-West t 值）：", "", *_ic_table(seg), ""]
    rows = ["| 配对 | 月数 | 月均 IC | IC 信息比 | 正 IC 月份占比 | 最差月 |", "|---|---|---|---|---|---|"]
    for key, st in seg["stability"].items():
        if not st.get("months"):
            continue
        rows.append(f"| {_pair_name(key)} | {st['months']} | {_f(st.get('mean'), 3, True)} | {_f(st.get('ir'))} | "
                    f"{_f(st.get('share_positive'), 2)} | {_f(st.get('worst'), 3, True)} |")
    if len(rows) > 2:
        lines += ["稳定性（逐月 IC）：", "", *rows, ""]
    rows = ["| 配对 | 基准 R² | 加入信号后 R² | 信号系数 | 信号 t 值 | 样本 |", "|---|---|---|---|---|---|"]
    for key, inc in seg["incremental"].items():
        if "r2_with_score" not in inc:
            continue
        rows.append(f"| {_pair_name(key)} | {_f(inc['r2_baselines'], 4)} | {_f(inc['r2_with_score'], 4)} | "
                    f"{_f(inc['coef_score'], 3, True)} | {_f(inc['t_score'])} | {inc['n']} |")
    if len(rows) > 2:
        used = next((inc.get("baselines") for inc in seg["incremental"].values() if inc.get("baselines")), [])
        lines += [f"相对价格基准的增量（秩回归，基准因子：{', '.join(used) or '无'}）：", "", *rows, ""]
    rows = ["| 配对 | 全部 | 趋势 | 震荡 | 高波动 |", "|---|---|---|---|---|"]
    for key, groups in seg["hit_rates"].items():
        cells = []
        for g in groups:
            cells.append("—" if g["hit_rate"] is None else f"{g['hit_rate'] * 100:.0f}%（{g['n']}）")
        rows.append(f"| {_pair_name(key)} | " + " | ".join(cells) + " |")
    if len(rows) > 2:
        lines += ["分行情状态的命中率（只算 |信号| ≥ 0.1 的决策，括号内为次数）：", "", *rows, ""]
    study = seg.get("event_study") or {}
    if study.get("events"):
        lines += [f"事件研究（1d 信号{study['rule']} 的时点，共 {study['events']} 次，按变化方向取正负，单位基点）：", ""]
        header = [k for k in EVENT_OFFSETS if k in study["path"]]
        names = {"before_1d": "前 1 天", "before_4h": "前 4 小时", "after_1h": "后 1 小时", "after_4h": "后 4 小时",
                 "after_12h": "后 12 小时", "after_1d": "后 1 天", "after_3d": "后 3 天", "after_1w": "后 1 周"}
        lines.append("| " + " | ".join(names[k] for k in header) + " |")
        lines.append("|" + "---|" * len(header))
        lines.append("| " + " | ".join(f"{_f(study['path'][k]['mean_bps'], 1, True)}（t {_f(study['path'][k]['t'])}）"
                                        for k in header) + " |")
        lines += ["", "“前”两列是信号变动之前价格已经走了多少：数值大说明信号在追价格。", ""]
    strat = seg.get("strategy") or {}
    if strat.get("signal_1d", {}).get("periods"):
        rows = ["| 策略 | 年化收益（扣成本） | 年化收益（未扣成本） | 夏普（扣成本） | 最大回撤 | 年换手 |", "|---|---|---|---|---|---|"]
        names = {"signal_1d": "按 1d 信号持仓", "buy_and_hold": "一直持有", "momentum_1w": "1 周动量方向"}
        for key, s in strat.items():
            if not s.get("periods"):
                continue
            rows.append(f"| {names[key]} | {_f(s['net']['annual_return_pct'], 1)}% | {_f(s['gross']['annual_return_pct'], 1)}% | "
                        f"{_f(s['net']['sharpe'])} | {_f(s['net']['max_drawdown_pct'], 1)}% | {_f(s['turnover_per_year'], 0)} |")
        lines += [f"简单跟随策略（每次决策后按信号持仓到下一次决策，成本每边 {strat['signal_1d']['cost_bps_per_side']} 基点）：",
                  "", *rows, ""]
    return lines


def _cost_source(cost: dict) -> str:
    source = str(cost.get("source") or "")
    if source.startswith("calibrated"):
        return "按经纪商报价校准：" + source.removeprefix("calibrated").strip()
    return "默认值，还没有用经纪商数据校准"


def render_report(result: dict, *, title: str, manifest: dict | None = None) -> str:
    manifest = manifest or {}
    lines = [f"# 回测报告：{title}", ""]
    if manifest:
        lines.append(f"- 运行标签 `{manifest.get('run_label', '')}`，区间 {str(manifest.get('start', ''))[:10]} 至 "
                     f"{str(manifest.get('end', ''))[:10]}，研判类型 {', '.join(manifest.get('kinds') or [])}")
        models = manifest.get("models") or {}
        if models:
            lines.append(f"- 模型：抽取 {models.get('extract')}，滚动 {models.get('rolling')}，每日 {models.get('daily')}，"
                         f"叙事线 {models.get('threads')}")
        if manifest.get("exclude_sources"):
            lines.append(f"- 排除的资讯源：{', '.join(manifest['exclude_sources'])}")
        policy = manifest.get("x_accounts")
        if policy == "all":
            lines.append("- X 账号：全部使用。名单是 2026 年定的，回放早年时有事后挑选的偏差。")
        elif policy == "added":
            lines.append("- X 账号：只用决策时已经纳入名单的账号。")
        if manifest.get("contaminated"):
            lines += ["", f"> 注意：模型训练数据截止于 {manifest.get('clean_after')}，回放区间有一部分在此之前。"
                          "这部分结果可能含有模型对后来行情的记忆，只能当作上限看。"]
    lines += ["", f"- 成交规则：决策后 {result.get('entry_delay_minutes', 5):.0f} 分钟起的第一根 K 线开盘成交；"
                  f"收益为对数收益（基点）",
              f"- 成本：每边 {result.get('cost', {}).get('cost_bps_per_side')} 基点（{_cost_source(result.get('cost') or {})}）",
              f"- 留出期从 {str(result.get('holdout_start', ''))[:10]} 开始，不参与调参",
              f"- 交易所价格覆盖：{str((result.get('prices') or {}).get('first') or '—')[:10]} 至 "
              f"{str((result.get('prices') or {}).get('last') or '—')[:10]}", ""]
    kinds = result.get("kinds") or {}
    if not kinds:
        return "\n".join(lines + ["没有信号可评估。", ""])
    lines += ["## 结论", ""]
    for kind, res in kinds.items():
        g = res["gate"]
        verdict = "通过" if g["passed"] else "未通过"
        checks = "；".join(f"{c['pair'].replace('|', ' → ')} t = {_f(c['t'])}" for c in g["checks"])
        lines.append(f"- **{KIND_NAMES.get(kind, kind)}**：关口{verdict}（看{SEGMENT_NAMES[g['segment']]}，{checks}）")
    lines += ["", f"关口规则：{next(iter(kinds.values()))['gate']['rule']}。", ""]
    for kind, res in kinds.items():
        lines += [f"## {KIND_NAMES.get(kind, kind)}", "",
                  f"{res['decisions']} 次决策，间隔约 {res['step_hours']} 小时；有 1 天后收益的 {res['with_returns']} 次。"
                  f"模型 {', '.join(res.get('models') or [])}。", ""]
        for name, seg in res["segments"].items():
            if seg.get("too_few"):
                lines += [f"#### {SEGMENT_NAMES.get(name, name)}", "", f"只有 {seg['decisions']} 次决策，太少，不计算。", ""]
                continue
            lines += _segment_section(name, seg)
    lines += [
        "## 方法说明", "",
        "- rank IC 是信号与之后收益的 Spearman 相关；收益区间比决策间隔长时，相邻样本重叠，t 值用 Newey-West 方法修正。",
        "- 增量检验把收益的秩对动量（1 天、1 周、1 个月）和资金费率的秩回归，再加入信号，看信号的系数和 t 值。",
        f"- 行情状态按决策当天 0 点之前的数据划分：7 天波动率高于过去一年 80% 分位为{REGIME_NAMES['high_vol']}；"
        f"否则 20 天涨跌超过 1 个标准差为{REGIME_NAMES['trend']}，其余为{REGIME_NAMES['range']}。",
        "- 简单跟随策略只用来对比量级，不是交易方案；实盘规则由 MT5 侧决定。", "",
    ]
    return "\n".join(lines)


def write_outputs(folder: Path, result: dict, report: str) -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    json_path = folder / "evaluation.json"
    md_path = folder / "report.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    md_path.write_text(report, encoding="utf-8")
    return md_path, json_path
