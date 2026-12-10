"""Stage 4: evaluation statistics, prices after decisions, replays and the scheduler."""

from __future__ import annotations

import json
import math
import subprocess
import threading
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from qt861 import cli
from qt861.ai.models import model_info
from qt861.ai.prompts import load_prompt
from qt861.backtest import metrics
from qt861.backtest.replay import (
    USAGE,
    Replay,
    ReplayError,
    ReplaySpec,
    decision_times,
    list_replays,
    watchlist_filter,
)
from qt861.backtest.report import evaluate, render_report
from qt861.backtest.returns import PriceHistory
from qt861.clock import to_iso
from qt861.config import REPO_ROOT, Paths, Settings, load_instruments, load_settings
from qt861.market.store import SeriesKey, write_parquet
from qt861.ops.scheduler import Job, Lane, StatusFile, last_aligned, next_aligned
from qt861.store.news_db import Item, NewsStore, SourceRecord
from qt861.store.signals import HorizonSignal, SignalRun, SignalStore

from ai_fakes import FakeTransport, ModelBehaviour, purpose_of
from conftest import Clock, ts


@pytest.fixture
def btc():
    return load_instruments(REPO_ROOT / "config")["BTC"]


# -------------------------------------------------------------------- metrics


def test_newey_west_matches_ols_and_widens_with_overlap():
    rng = np.random.default_rng(3)
    x = rng.normal(size=400)
    y = 0.5 * x + rng.normal(size=400)
    fit = metrics.newey_west(y, x, lags=0)
    beta = np.linalg.lstsq(np.column_stack([np.ones(400), x]), y, rcond=None)[0]
    assert fit["beta"] == pytest.approx(beta.tolist())
    # Overlapping returns (a 20-period moving sum) and a slow signal: the plain standard
    # error is far too small, Newey-West widens it.
    slow = np.convolve(rng.normal(size=419), np.ones(20) / 20, "valid")
    noise = np.convolve(rng.normal(size=419), np.ones(20), "valid")
    overlapped = 0.1 * slow + noise
    plain = metrics.newey_west(overlapped, slow, lags=0)
    robust = metrics.newey_west(overlapped, slow, lags=19)
    assert robust["se"][1] > 1.5 * plain["se"][1]
    assert metrics.lags_for(timedelta(days=7), timedelta(hours=4)) == 41
    assert metrics.lags_for(timedelta(hours=4), timedelta(days=1)) == 1


def test_rank_ic_hit_rates_and_increment():
    rng = np.random.default_rng(7)
    n = 300
    momentum = rng.normal(size=n)
    news = rng.normal(size=n)
    ret = 0.4 * momentum + 0.4 * news + rng.normal(size=n)
    ic = metrics.rank_ic(news, ret, lags=1)
    assert ic["ic"] > 0.2 and ic["t"] > 3 and ic["n"] == n
    assert metrics.rank_ic(rng.normal(size=n), ret, lags=1)["t"] < 3
    assert metrics.rank_ic(news[:5], ret[:5], lags=1)["ic"] is None  # too few observations
    inc = metrics.incremental(ret, news, pd.DataFrame({"mom": momentum, "empty": np.full(n, np.nan)}), lags=1)
    assert inc["baselines"] == ["mom"] and inc["t_score"] > 3 and inc["delta_r2"] > 0.05
    # A score that is only momentum in disguise adds nothing.
    copy = metrics.incremental(ret, momentum + 0.01 * rng.normal(size=n), pd.DataFrame({"mom": momentum}), lags=1)
    assert abs(copy["t_score"]) < 3
    regimes = ["trend"] * 100 + ["range"] * 100 + ["high_vol"] * 100
    rows = {r["regime"]: r for r in metrics.hit_rates(news, ret, regimes)}
    assert rows["all"]["hit_rate"] > 0.55 and rows["trend"]["n"] > 50


def test_event_study_and_strategy():
    times = pd.date_range("2026-01-01", periods=60, freq="1D", tz="UTC")
    score = np.array([0.0, 0.5] * 30)
    paths = pd.DataFrame({"after_1d": np.where(np.diff(score, prepend=0) > 0, 100.0, -100.0)})
    study = metrics.event_study(times, score, paths, threshold=0.3)
    assert study["events"] == 59 and study["path"]["after_1d"]["mean_bps"] == pytest.approx(100.0)
    prices = 100 * np.cumprod(np.full(60, 1.01))
    always_long = metrics.strategy(times, np.ones(60), prices, cost_bps=10)
    assert always_long["gross"]["total_return_pct"] == pytest.approx((1.01 ** 59 - 1) * 100, abs=0.01)
    assert always_long["net"]["total_return_pct"] < always_long["gross"]["total_return_pct"]
    assert always_long["periods_per_year"] == pytest.approx(365)
    flat = metrics.strategy(times, np.zeros(60), prices, cost_bps=10)
    assert flat["net"]["total_return_pct"] == 0


# ------------------------------------------------------------------ prices


def write_bars(market_dir, start: str, end: str, seed: int = 1) -> pd.DataFrame:
    times = pd.date_range(start, end, freq="1min", inclusive="left", tz="UTC")
    rng = np.random.default_rng(seed)
    close = np.exp(np.log(50_000) + np.cumsum(rng.normal(0, 0.0008, len(times))))
    open_ = np.concatenate([[close[0]], close[:-1]])
    frame = pd.DataFrame({"open_time": times, "open": open_, "high": np.maximum(open_, close),
                          "low": np.minimum(open_, close), "close": close, "volume": 1.0})
    key = SeriesKey("binance", "spot", "klines", "BTCUSDT", "1m")
    for period, part in frame.groupby(frame["open_time"].dt.strftime("%Y-%m")):
        write_parquet(key.folder(market_dir) / f"{period}.parquet", part.reset_index(drop=True))
    return frame


@pytest.fixture(scope="module")
def bars(tmp_path_factory):
    market = tmp_path_factory.mktemp("market")
    frame = write_bars(market, "2025-11-01", "2026-05-01")
    return market, frame.set_index("open_time")


def test_forward_returns_baselines_and_regimes(bars, btc):
    market, frame = bars
    prices = PriceHistory(market, btc, ts("2026-02-01 00:00"), ts("2026-03-01 00:00"))
    as_of = [ts("2026-02-01 00:10"), ts("2026-02-10 08:00")]
    fwd = prices.forward_returns(as_of, entry_delay=timedelta(minutes=5))
    entry = frame.loc[pd.Timestamp("2026-02-01 00:15", tz="UTC"), "open"]
    exit_ = frame.loc[pd.Timestamp("2026-02-02 00:15", tz="UTC"), "open"]
    assert fwd["entry_price"][0] == pytest.approx(entry)
    assert fwd["ret_1d"][0] == pytest.approx(math.log(exit_ / entry) * 1e4)
    base = prices.baselines(as_of)
    # Known at 00:10: the bar that opened at 00:09 (closed 00:10), versus one day earlier.
    now_close = frame.loc[pd.Timestamp("2026-02-01 00:09", tz="UTC"), "close"]
    day_close = frame.loc[pd.Timestamp("2026-01-31 00:09", tz="UTC"), "close"]
    assert base["mom_1d"][0] == pytest.approx(math.log(now_close / day_close) * 1e4)
    assert base["funding"].isna().all()  # no funding data stored
    regimes = prices.regimes([ts("2026-04-20 12:00")])
    assert regimes[0] in ("trend", "range", "high_vol")
    # After the data ends there is no return, not a made-up one.
    full = PriceHistory(market, btc, ts("2026-04-01 00:00"), ts("2026-04-30 12:00"))
    late = full.forward_returns([ts("2026-04-30 12:00")], entry_delay=timedelta(minutes=5))
    assert math.isnan(late["ret_1w"][0]) and not math.isnan(late["ret_4h"][0])


def _signal_store(path, frame, *, cheat: bool, seed: int = 5) -> SignalStore:
    store = SignalStore(path)
    rng = np.random.default_rng(seed)
    day = ts("2026-01-05 00:10")
    while day <= ts("2026-04-20 00:10"):
        entry = frame.loc[pd.Timestamp(day + timedelta(minutes=5)), "open"]
        later = frame.loc[pd.Timestamp(day + timedelta(days=1, minutes=5)), "open"]
        week = frame.loc[pd.Timestamp(day + timedelta(days=7, minutes=5)), "open"]
        if cheat:  # knows the future: the evaluation must find it
            s1 = float(np.clip(math.log(later / entry) * 30 + rng.normal(0, 0.2), -1, 1))
            s7 = float(np.clip(math.log(week / entry) * 10 + rng.normal(0, 0.2), -1, 1))
        else:
            s1, s7 = float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1))
        store.write_run(SignalRun(as_of=day, instrument="BTC", kind="daily", mode="replay", model_id="m",
                                  prompt_version="p", valid_until=day + timedelta(hours=26),
                                  signals=[HorizonSignal("1d", s1, 0.5), HorizonSignal("1w", s7, 0.5),
                                           HorizonSignal("1m", 0.0, 0.1)]), now=ts("2026-12-01 00:00"))
        day += timedelta(days=1)
    return store


def test_evaluation_finds_a_real_signal_and_rejects_noise(tmp_path, bars, btc):
    market, frame = bars
    prices = PriceHistory(market, btc, ts("2026-01-05 00:00"), ts("2026-04-21 00:00"))
    holdout_start = ts("2026-03-20 00:00")
    with _signal_store(tmp_path / "cheat.db", frame, cheat=True) as store:
        rows = store.rows(mode="replay")
    good = evaluate(rows, prices, cutoff=None, holdout_start=holdout_start)
    daily = good["kinds"]["daily"]
    assert daily["decisions"] == 106 and daily["entry_delay_minutes"] == 15  # no live record yet
    holdout = daily["segments"]["holdout"]
    assert holdout["rank_ic"]["1d|1d"]["ic"] > 0.5
    assert daily["gate"]["passed"] and daily["gate"]["verdict"] == "passed"
    check = daily["gate"]["checks"][0]
    assert check["t"] >= 2.24 and check["nonoverlapping"]["checked"] and check["nonoverlapping"]["coef"] > 0
    assert set(daily["sensitivity"]) == {"5", "15", "30"}
    assert daily["segments"]["all"]["strategy"]["signal_1d"]["net"]["sharpe"] > 3
    assert daily["segments"]["all"]["event_study"]["events"] >= 10
    text = render_report(good, title="测试", manifest={"run_label": "replay:t", "start": "2026-01-05",
                                                       "end": "2026-04-20", "kinds": ["daily"], "x_accounts": "all",
                                                       "contaminated": True, "clean_after": "2026-06-30"})
    for expected in ("# 回测报告：测试", "关口通过", "秩相关系数", "事件研究", "分行情状态的命中率", "相对价格基准的增量",
                     "事后挑选的偏差", "只能当作上限看", "入场延迟的敏感性", "事先固定"):
        assert expected in text, expected
    json.dumps(good)  # the result is JSON-ready

    with _signal_store(tmp_path / "noise.db", frame, cheat=False) as store:
        noise = evaluate(store.rows(mode="replay"), prices, holdout_start=holdout_start)
    assert not noise["kinds"]["daily"]["gate"]["passed"]
    assert abs(noise["kinds"]["daily"]["segments"]["all"]["rank_ic"]["1d|1d"]["ic"]) < 0.25

    # B4: no fixed held-out period, or too few decisions in it: no verdict, and never a
    # fall-back to the data that was used for tuning.
    unset = evaluate(rows, prices)["kinds"]["daily"]
    assert unset["gate"]["verdict"] == "not_set" and not unset["gate"]["passed"]
    assert "holdout" not in unset["segments"]
    short = evaluate(rows, prices, holdout_start=ts("2026-04-10 00:00"))["kinds"]["daily"]
    assert short["gate"]["verdict"] == "undetermined" and not short["gate"]["passed"]
    assert "无法判断" in render_report(evaluate(rows, prices, holdout_start=ts("2026-04-10 00:00")), title="t")


def test_live_rows_enter_after_they_were_written(tmp_path, bars, btc):
    """B3: a live row written 9 minutes after its decision time trades after that."""
    from qt861.backtest.report import _entry_moments, live_writing_lags, signal_frame

    market, frame = bars
    store = SignalStore(tmp_path / "live.db")
    as_of = ts("2026-02-01 00:10")
    store.write_run(SignalRun(as_of=as_of, instrument="BTC", kind="daily", mode="live", model_id="m",
                              prompt_version="p", valid_until=as_of + timedelta(hours=26),
                              signals=[HorizonSignal("1d", 0.5, 0.5)]), now=as_of + timedelta(minutes=9))
    rows = store.rows(mode="live")
    signals = signal_frame(rows)
    entries = _entry_moments(signals, live=True, delay=timedelta(minutes=5))
    assert entries == [as_of + timedelta(minutes=9)]
    prices = PriceHistory(market, btc, ts("2026-01-20 00:00"), ts("2026-02-10 00:00"))
    fwd = prices.forward_returns([as_of], entry_after=entries)
    assert fwd["entry_price"][0] == pytest.approx(frame.loc[pd.Timestamp("2026-02-01 00:19", tz="UTC"), "open"])
    assert live_writing_lags(rows) == {"daily": timedelta(minutes=9)}
    store.close()


def test_prompt_versions_are_evaluated_separately(tmp_path, bars, btc):
    market, frame = bars
    store = SignalStore(tmp_path / "v.db")
    day = ts("2026-01-05 00:10")
    while day <= ts("2026-04-20 00:10"):
        version = "synth-v1" if day < ts("2026-03-01 00:00") else "synth-v2"
        store.write_run(SignalRun(as_of=day, instrument="BTC", kind="daily", mode="replay", model_id="m",
                                  prompt_version=version, valid_until=day + timedelta(hours=26),
                                  signals=[HorizonSignal("1d", 0.1, 0.5)]), now=ts("2026-12-01 00:00"))
        day += timedelta(days=1)
    prices = PriceHistory(market, btc, ts("2026-01-05 00:00"), ts("2026-04-21 00:00"))
    result = evaluate(store.rows(mode="replay"), prices, holdout_start=ts("2026-03-20 00:00"))
    assert set(result["kinds"]) == {"daily@synth-v1", "daily@synth-v2"}
    assert result["kinds"]["daily@synth-v1"]["decisions"] == 55
    assert result["kinds"]["daily@synth-v1"]["gate"]["verdict"] == "undetermined"  # no v1 rows in the held-out period
    assert "提示词 synth-v2" in render_report(result, title="t")
    store.close()


# -------------------------------------------------------------------- replay


def test_decision_times_follow_the_live_schedule():
    times = decision_times(ts("2026-01-01 03:00"), ts("2026-01-02 00:10"), ("rolling", "daily"))
    assert times[0] == (ts("2026-01-01 04:00"), "rolling")
    assert (ts("2026-01-02 00:00"), "rolling") in times and times[-1] == (ts("2026-01-02 00:10"), "daily")
    assert [t for t, k in times if k == "daily"] == [ts("2026-01-02 00:10")]  # 01-01 00:10 is before the start


def _replay_settings(**changes) -> Settings:
    raw = json.loads(json.dumps(load_settings(REPO_ROOT / "config").raw))
    raw.update(changes)
    return Settings(raw)


def _history_news(paths: Paths) -> None:
    with NewsStore(paths.news_db) as news:
        news.register_source(SourceRecord("coindesk", "rss", "CoinDesk", "media"), ts("2026-01-01 00:00"))
        news.register_source(SourceRecord("theblock", "rss", "The Block", "media"), ts("2026-01-01 00:00"))
        # Backfilled history: visible 15 minutes after publication.
        news.record_items("coindesk", [
            Item(key="a1", title="Spot bitcoin ETF inflows hit a record", url="https://n/a1",
                 published_at=ts("2026-01-15 12:00")),
            Item(key="a3", title="Exchange hack drains hot wallet", url="https://n/a3",
                 published_at=ts("2026-01-16 09:00")),
        ], seen_at=ts("2026-12-09 00:00"), ingest_mode="backfill")
        news.record_items("theblock", [
            Item(key="b1", title="Record ETF inflows continue for bitcoin funds", url="https://n/b1",
                 published_at=ts("2026-01-15 14:00")),
        ], seen_at=ts("2026-12-09 00:00"), ingest_mode="backfill")


def test_clean_window_replay_end_to_end(tmp_path, btc):
    paths = Paths(tmp_path / "data")
    _history_news(paths)
    transport = FakeTransport(ModelBehaviour())
    spec = ReplaySpec(label="clean-test", start=ts("2026-01-15 00:00"), end=ts("2026-01-18 00:10"))
    replay = Replay(paths=paths, settings=_replay_settings(), instruments=[btc], spec=spec, transport=transport,
                    now=Clock(ts("2026-12-09 12:00")))
    assert not replay.contaminated and replay.clean_after.isoformat() == "2025-08-31"
    estimate = replay.estimate()
    assert estimate["extraction"]["items"] == 3 and estimate["decisions"]["daily"]["decisions"] == 4
    assert estimate["total_usd"] > 0

    lines: list[str] = []
    outcome = replay.run(progress=lines.append, sleep=lambda s: None)
    assert outcome.done == 4 and outcome.failed == 0, outcome.errors
    # Extraction went through one half-price batch with the clean-window model.
    assert len(transport.batches) == 1
    batch_params = [p for _, p in transport.batches["batch1"]]
    assert {p["model"] for p in batch_params} == {"claude-haiku-4-5"}
    assert all("effort" not in p["output_config"] for p in batch_params)
    # Decisions: Opus 4.6 with adaptive thinking, never with fallbacks.
    synth = [(p, fb) for p, fb in transport.sent if purpose_of(p) == "synth"]
    assert synth and {p["model"] for p, _ in synth} == {"claude-opus-4-6"}
    assert all(p["thinking"] == {"type": "adaptive"} for p, _ in synth)
    assert not any(fb for _, fb in transport.sent)

    folder = paths.root / "replays" / "clean-test"
    with SignalStore(folder / "signals.db") as store:
        rows = store.rows(mode="replay", kind="daily")
    assert len({r.as_of for r in rows}) == 4 and (folder / "signals.csv").is_file()
    # No seeded threads: the replay found its own themes.
    from qt861.store.research_db import ResearchStore

    with ResearchStore(paths.research_db) as research:
        threads = research.threads_as_of("replay:clean-test", ts("2026-01-18 00:10"))
        assert "rates_path" not in threads and "exchange_security" in threads
        # The 1/15 decision saw nothing published at 12:00 that day; 1/16 saw it.
        first = research.synth_runs("replay:clean-test", "BTC", ts("2026-01-14"), ts("2026-01-15 01:00"))
        assert "ETF" not in first[0]["input_json"]
        second = research.synth_runs("replay:clean-test", "BTC", ts("2026-01-15 01:00"), ts("2026-01-16 01:00"))
        assert "现货比特币 ETF 单日净流入创纪录" in second[0]["input_json"]
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "done" and manifest["models"]["daily"] == "claude-opus-4-6"
    assert manifest["contaminated"] is False and manifest["run_label"] == "replay:clean-test"
    # Review: the manifest keeps every prompt in full, not only its name and hash.
    assert set(manifest["prompts"]) == set(manifest["prompt_versions"].values())
    for name, version in manifest["prompt_versions"].items():
        assert manifest["prompts"][version] == load_prompt(name).text
    with ResearchStore(paths.research_db) as research:
        for name in ("extract", "threads", "synth"):
            assert research.prompt_text(load_prompt(name).version) == load_prompt(name).text
    assert list_replays(paths)[0]["label"] == "clean-test"

    # Started again: everything is already frozen, nothing is called.
    calls = len(transport.sent)
    again = replay.run(progress=lines.append, sleep=lambda s: None)
    assert again.skipped == 4 and again.done == 0 and len(transport.sent) == calls


def test_replay_estimate_prices_the_cache_write(tmp_path, btc):
    # Review: the main decision call writes its context to the prompt cache at 1.25 x the
    # input price, and only the samples after it read the cache.
    spec = ReplaySpec(label="cost", start=ts("2026-01-15 00:00"), end=ts("2026-01-16 00:10"))
    replay = Replay(paths=Paths(tmp_path / "data"), settings=_replay_settings(), instruments=[btc], spec=spec,
                    now=Clock(ts("2026-12-09 12:00")))
    daily = replay.estimate()["decisions"]["daily"]
    usage = USAGE["daily"]
    # Opus 4.6: $5 input, $25 output, $0.50 cache read per million tokens.
    main = (usage["input"] * 5.0 * 1.25 + usage["output"] * 25.0) / 1e6
    samples = (replay.models.samples - 1) * (usage["input"] * 0.50 + usage["sample_output"] * 25.0) / 1e6
    thread = model_info(replay.models.threads_model).cost(USAGE["threads"]["input"], USAGE["threads"]["output"])
    assert daily["per_decision_usd"] == round(main + samples + thread, 3)


def test_replay_commit_marks_uncommitted_changes(monkeypatch):
    # Review: a commit id alone does not say which code ran when files were changed.
    from qt861.backtest import replay as replay_module

    answers = {"rev-parse": "abc1234\n", "status": " M src/qt861/ai/extract.py\n"}

    def fake_run(args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout=answers[args[1]], stderr="")

    monkeypatch.setattr(replay_module.subprocess, "run", fake_run)
    assert replay_module._git_commit() == "abc1234-dirty"
    answers["status"] = ""
    assert replay_module._git_commit() == "abc1234"


def test_contaminated_replay_needs_consent(tmp_path, btc):
    paths = Paths(tmp_path / "data")
    spec = ReplaySpec(label="full", start=ts("2024-01-01 00:00"), end=ts("2024-02-01 00:00"), model_set="live")
    replay = Replay(paths=paths, settings=_replay_settings(), instruments=[btc], spec=spec)
    assert replay.contaminated
    with pytest.raises(ReplayError, match="remember"):
        replay.check_window()
    spec.allow_contaminated = True
    Replay(paths=paths, settings=_replay_settings(), instruments=[btc], spec=spec).check_window()
    with pytest.raises(ReplayError, match="label"):
        ReplaySpec(label="Bad Label", start=ts("2026-01-01"), end=ts("2026-02-01")).validate()


def test_watchlist_filter_respects_added_dates(tmp_path):
    watchlist = tmp_path / "w.yaml"
    watchlist.write_text("accounts:\n  - {username: early, added: '2025-01-01'}\n  - {username: late, added: '2026-12-09'}\n",
                         encoding="utf-8")
    config = type("C", (), {"sources": [type("S", (), {"kind": "x", "id": "x_btc",
                                                        "options": {"watchlist": str(watchlist)}})()]})()
    allow = watchlist_filter(config, tmp_path)

    def post(author):
        return type("I", (), {"source_id": "x_btc", "author": author})()

    assert allow(post("Early"), ts("2026-01-01 00:00"))
    assert not allow(post("late"), ts("2026-01-01 00:00"))
    assert allow(post("late"), ts("2026-12-10 00:00"))
    assert not allow(post("stranger"), ts("2026-12-10 00:00"))
    assert allow(type("I", (), {"source_id": "coindesk", "author": None})(), ts("2026-01-01 00:00"))


# ----------------------------------------------------------------- scheduler


def test_slot_arithmetic_and_catch_up():
    four = timedelta(hours=4)
    assert next_aligned(ts("2026-12-09 03:59"), four) == ts("2026-12-09 04:00")
    assert next_aligned(ts("2026-12-09 04:00"), four) == ts("2026-12-09 08:00")
    assert last_aligned(ts("2026-12-09 04:00"), four) == ts("2026-12-09 04:00")
    daily = timedelta(days=1)
    ten = timedelta(minutes=10)
    assert next_aligned(ts("2026-12-09 00:05"), daily, ten) == ts("2026-12-09 00:10")
    assert next_aligned(ts("2026-12-09 00:10"), daily, ten) == ts("2026-12-10 00:10")
    done: set = set()
    job = Job("rolling", "ai", lambda due: None, four, slot=True, delay=timedelta(minutes=2),
              done=lambda due: due in done)
    # Restarted 20 minutes after a slot that never ran: run it now (still within the hour).
    assert job.first_due(ts("2026-12-09 04:20")) == ts("2026-12-09 04:00")
    done.add(ts("2026-12-09 04:00"))
    assert job.first_due(ts("2026-12-09 04:20")) == ts("2026-12-09 08:00")
    # Too late for a live signal: wait for the next slot.
    assert job.first_due(ts("2026-12-09 05:30")) == ts("2026-12-09 08:00")
    assert job.next_due(ts("2026-12-09 04:00"), ts("2026-12-09 04:07")) == ts("2026-12-09 08:00")


def test_lane_runs_due_jobs_and_survives_failures(tmp_path, caplog):
    clock = Clock(ts("2026-12-09 10:00"))
    seen: list[tuple[str, datetime]] = []

    def good(due):
        seen.append(("good", due))
        return "fine"

    def bad(due):
        seen.append(("bad", due))
        raise RuntimeError("boom at https://api.stlouisfed.org/fred/x?series_id=A&api_key=SECRETKEY1")

    status = StatusFile(tmp_path / "run.json", now=clock)
    stop = threading.Event()
    jobs = [Job("good", "x", good, timedelta(minutes=10)), Job("bad", "x", bad, timedelta(minutes=30))]
    lane = Lane("x", jobs, stop, status, now=clock, max_wait=0.0)
    for job in jobs:
        lane.due[job.name] = job.first_due(clock())
    assert lane.step().name == "good" and lane.step().name == "bad"
    assert lane.step() is None  # nothing due yet
    clock.advance(minutes=10)
    assert lane.step().name == "good"
    payload = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert payload["jobs"]["bad"]["last_ok"] is False and "boom" in payload["jobs"]["bad"]["last_error"]
    assert payload["jobs"]["good"]["runs"] == 2 and payload["jobs"]["good"]["next_due"].startswith("2026-12-09T10:20")
    # Keys in error text stay out of run.json and the log.
    assert "SECRETKEY1" not in (tmp_path / "run.json").read_text(encoding="utf-8")
    assert "boom" in caplog.text and "SECRETKEY1" not in caplog.text


def test_a_named_job_failure_is_logged_in_one_line(tmp_path, caplog):
    # Re-run on real data: with Binance blocked, every market_sync run logged a full
    # traceback, one a minute around the clock. Unexpected errors keep theirs.
    from qt861.ops.scheduler import JobFailed

    clock = Clock(ts("2026-12-09 10:00"))

    def named(due):
        raise JobFailed("failed: binance spot klines (HTTP 451); 2/3 series updated")

    def unexpected(due):
        raise KeyError("close")

    status = StatusFile(tmp_path / "run.json", now=clock)
    jobs = [Job("named", "x", named, timedelta(minutes=1)), Job("unexpected", "x", unexpected, timedelta(minutes=1))]
    lane = Lane("x", jobs, threading.Event(), status, now=clock, max_wait=0.0)
    for job in jobs:
        lane.due[job.name] = job.first_due(clock())
    with caplog.at_level("ERROR"):
        assert lane.step().name == "named" and lane.step().name == "unexpected"
    messages = [record.getMessage() for record in caplog.records]
    assert "named failed: failed: binance spot klines (HTTP 451); 2/3 series updated" in messages
    assert not any(m.startswith("named failed") and "Traceback" in m for m in messages)
    assert any(m.startswith("unexpected failed") and "Traceback" in m for m in messages)
    payload = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert payload["jobs"]["named"]["last_error"] == "failed: binance spot klines (HTTP 451); 2/3 series updated"
    assert payload["jobs"]["unexpected"]["last_error"].startswith("KeyError")


def test_run_once_and_status_commands(tmp_path, capsys):
    data = ["--data", str(tmp_path / "data")]
    assert cli.main([*data, "init"]) == 0
    assert cli.main([*data, "run", "--once", "--no-news", "--no-market", "--no-imports", "--no-model"]) == 0
    assert cli.main([*data, "status"]) == 0
    out = capsys.readouterr().out
    assert "rolling" in out and "ok" in out
    # The installation check never writes live rows (L1): its decisions are tests.
    with SignalStore(tmp_path / "data" / "signals" / "signals.db") as store:
        assert store.rows() == []
    with SignalStore(tmp_path / "data" / "check" / "signals.db") as store:
        assert {r.kind for r in store.rows()} == {"bottom_up"}
    assert not (tmp_path / "data" / "signals" / "signal_table.csv").exists()
    assert cli.main([*data, "backtest", "list"]) == 0
    assert "no replays yet" in capsys.readouterr().out
    # A replay dry run prints the estimate and spends nothing; an early start with the
    # current models is refused without --allow-contaminated.
    assert cli.main([*data, "backtest", "replay", "--label", "dry", "--start", "2025-09-01",
                     "--end", "2025-09-10"]) == 0
    out = capsys.readouterr().out
    assert "estimated total" in out and "dry run" in out
    with pytest.raises(SystemExit, match="remember"):
        cli.main([*data, "backtest", "replay", "--label", "full", "--models", "live", "--start", "2024-01-01",
                  "--end", "2024-02-01"])
    assert to_iso(ts("2026-01-01 00:00")).endswith("Z")


def test_backup_copies_databases_and_keeps_recent_days(tmp_path, capsys):
    from qt861.config import Paths
    from qt861.ops.backup import backup

    data = tmp_path / "data"
    assert cli.main(["--data", str(data), "init"]) == 0
    paths = Paths(data)
    with SignalStore(paths.signals_db) as store:
        store.write_run(SignalRun(as_of=ts("2026-12-01 00:10"), instrument="BTC", kind="bottom_up",
                                  mode="live", model_id="code", prompt_version="v1",
                                  valid_until=ts("2026-12-02 02:10"), signals=[HorizonSignal("1d", 0.25, 0.5)]),
                        now=ts("2026-12-01 00:11"))
    (paths.briefings / "BTC").mkdir(parents=True, exist_ok=True)
    (paths.briefings / "BTC" / "latest.md").write_text("# 日报", encoding="utf-8")
    folder = tmp_path / "backup"
    (folder / "notes").mkdir(parents=True)  # not a dated copy: never removed
    for day in range(1, 5):
        backup(paths, folder, keep=2, now=ts(f"2026-12-0{day} 01:00"))
    kept = sorted(p.name for p in folder.iterdir())
    assert kept == ["2026-12-03", "2026-12-04", "notes"]
    copy = folder / "2026-12-04"
    with SignalStore(copy / "signals" / "signals.db") as store:
        assert [r.score for r in store.rows(mode="live")] == [0.25]
    assert (copy / "news" / "news.db").is_file() and (copy / "research" / "research.db").is_file()
    assert (copy / "briefings" / "BTC" / "latest.md").read_text(encoding="utf-8") == "# 日报"
    with pytest.raises(ValueError, match="inside the data folder"):
        backup(paths, data / "backup")
    assert cli.main(["--data", str(data), "backup", "--to", str(tmp_path / "other")]) == 0
    assert "backup written to" in capsys.readouterr().out


def test_weekly_x_account_check_is_not_repeated_on_restart(tmp_path, monkeypatch, capsys):
    from conftest import FakeHttp, response

    lookups = []

    def handler(url, params, headers):
        if "/users" in url:  # the account check
            lookups.append(url)
            names = params.get("usernames", "").split(",")
            return response({"data": [{"id": str(i), "username": n} for i, n in enumerate(names)]})
        # `run --once` also fetches every news source one time: answer with empty pages.
        if "api.x.com" in url:
            return response({"meta": {"result_count": 0}})
        if "gdeltproject" in url:
            return response({})
        return response('<?xml version="1.0"?><rss version="2.0"><channel><title>t</title></channel></rss>')

    data = ["--data", str(tmp_path / "data")]
    assert cli.main([*data, "init"]) == 0
    monkeypatch.setenv("X_BEARER_TOKEN", "TOKEN")
    monkeypatch.setattr(cli.Context, "http", lambda self: FakeHttp(handler))
    args = [*data, "run", "--once", "--no-market", "--no-imports", "--no-ai"]
    assert cli.main(args) == 0
    assert lookups and (tmp_path / "data" / "news" / "x_accounts.json").is_file()
    count = len(lookups)
    assert cli.main(args) == 0  # a restart within the week: no new (billed) lookups
    assert len(lookups) == count
    assert cli.main([*data, "status"]) == 0
    assert "x_accounts" in capsys.readouterr().out


def test_market_sync_fails_when_any_series_fails():
    # Live run 2026-12-10: Binance answered 451 to every request, yet market_sync showed
    # "ok, failures=0, 2/3 series updated": the status hid that the price feed was down.
    from qt861.market.live import SyncResult
    from qt861.ops.scheduler import _sync_summary

    ok = SyncResult("coinbase/spot/klines/BTC-USD/1m", rows=5)
    gap = SyncResult("kraken/spot/klines/XBTUSD/1m", rows=3, note="GAP 2026-12-07 11:27 to 2026-12-09 23:27 UTC")
    assert _sync_summary([ok, gap]) == "2/2 series updated; kraken/spot/klines/XBTUSD/1m: GAP 2026-12-07 11:27 to 2026-12-09 23:27 UTC"
    down = SyncResult("binance spot klines", error='FetchError: HTTP 451: {\n  "code": 0,\n  "msg": "Service unavailable"')
    with pytest.raises(RuntimeError) as failure:
        _sync_summary([down, ok, gap])
    assert str(failure.value).startswith("failed: binance spot klines (HTTP 451); 2/3 series updated")


def test_run_once_fetches_the_news_sources_too(tmp_path, monkeypatch, capsys):
    # Live run: `run --once` ran every job except the news sources, though its help says
    # it runs every job one time.
    from conftest import FakeHttp, response

    feed = ('<?xml version="1.0"?><rss version="2.0"><channel><title>t</title><item><title>Bitcoin</title>'
            '<link>https://example.com/a</link><guid>a</guid><pubDate>Wed, 09 Dec 2026 10:00:00 GMT</pubDate>'
            '</item></channel></rss>')

    def handler(url, params, headers):
        if "gdeltproject" in url:
            return response({})
        if "sec.gov/enforcement" in url:
            return response("Request Rate Threshold Exceeded", status=403)
        return response(feed)

    data = ["--data", str(tmp_path / "data")]
    assert cli.main([*data, "init"]) == 0
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    monkeypatch.setattr(cli.Context, "http", lambda self: FakeHttp(handler))
    assert cli.main([*data, "run", "--once", "--no-market", "--no-imports", "--no-ai"]) == 1
    assert cli.main([*data, "status"]) == 1
    news = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("news "))
    assert "FAILED" in news and "failed: sec_litigation (HTTP 403); 14/15 sources ok, 13 new items" in news


def test_only_one_scheduler_per_data_directory(tmp_path):
    import subprocess
    import sys

    from qt861.ops.lock import AlreadyRunning, lock_path, single_instance

    path = lock_path(tmp_path)
    with single_instance(path):
        # A second process on the same data directory is refused (the lock is the OS's).
        code = ("import sys; from qt861.ops.lock import single_instance, AlreadyRunning\n"
                f"try:\n    with single_instance({str(path)!r}): sys.exit(0)\n"
                "except AlreadyRunning as e:\n    print(e); sys.exit(3)")
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert done.returncode == 3 and "already running" in done.stdout
        with pytest.raises(SystemExit, match="already running"):
            cli.main(["--data", str(tmp_path), "run", "--once", "--no-news", "--no-market", "--no-imports",
                      "--no-model"])
    with single_instance(path):  # released when the holder ends
        pass
    with pytest.raises(AlreadyRunning), single_instance(path), single_instance(path):
        pass
