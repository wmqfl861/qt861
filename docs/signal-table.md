# 信号表接口约定（研究侧 → MT5 执行侧）

信号表是研究和执行之间唯一的接口。研究侧只往里写，执行侧只从里读。执行侧不需要也不应该读取资讯库、研究库或行情文件。

- 字段版本：`schema_version = 1`。读取方发现版本号不是 1 时应停止交易并报警。
- 所有时间都是 UTC，格式固定为 `YYYY-MM-DDTHH:MM:SS.mmmZ`（定宽，可以直接按字符串比较先后）。

## 1. 在哪里读

两种读法，内容相同，任选其一：

| 方式 | 位置 | 说明 |
| --- | --- | --- |
| SQLite 视图 | `<数据目录>/signals/signals.db` 里的视图 `signal_table` | 包含实时行和回放行，读取时必须按 `mode = 'live'` 过滤 |
| CSV 文件 | `<数据目录>/signals/signal_table.csv`，或 `qt861 signals export --out <路径>` 指定的位置 | 只含实时行。每次研判后整体重写，先写临时文件再原子替换 |

MT5 的 MQL5 程序只能读 `MQL5/Files` 或公共目录 `Terminal/Common/Files` 下的文件。要让 EA 直接读 CSV，就把导出路径设到公共目录里，例如：

```
qt861 signals export --out "%APPDATA%\MetaQuotes\Terminal\Common\Files\qt861\signal_table.csv"
```

定时运行（`qt861 run`）每次研判后都会自动导出，导出位置在 `config/settings.yaml` 的 `signals.export_paths` 里配置。

用 Python 读 SQLite 时请以只读方式打开，不要长时间持有事务：

```python
import sqlite3
conn = sqlite3.connect("file:C:/qt861-data/signals/signals.db?mode=ro", uri=True)
```

数据库使用 WAL 模式，同目录下的 `signals.db-wal` 和 `signals.db-shm` 文件必须可读，不要只复制 `signals.db` 一个文件。

## 2. 字段

每一行是「一次研判 × 一个周期」。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `as_of` | UTC 时间 | 决策时刻，也是信息截止时刻。这次研判只用到了首见时间不晚于它的资讯和行情 |
| `instrument` | 文本 | 标的代码，例如 `BTC`。和 `config/instruments/*.yaml` 的 `code` 一致；经纪商品种名在该文件的 `broker.symbol` |
| `kind` | 文本 | 信号来源：`rolling`（每 4 小时的滚动研判）、`daily`（每日深度研判）、`bottom_up`（代码按单条资讯分数汇总）、`blend`（以上几种的组合，回测定权重后启用） |
| `horizon` | 文本 | 周期：`1d`、`1w`、`1m` |
| `score` | −1 至 1 | 方向与强弱。正数看多，负数看空，0 为中性 |
| `conviction` | 0 至 1 | 置信度 |
| `event_risk` | 0 至 1，可为空 | 未来 72 小时已排期事件和尾部风险的高低 |
| `regime` | 文本，可为空 | 行情驱动类型：`macro`（宏观驱动）、`narrative`（叙事驱动）、`leverage`（杠杆与清算驱动）、`calm`（平静） |
| `valid_until` | UTC 时间 | 过了这个时刻，这一行就失效了（`rolling` 和 `bottom_up` 默认 `as_of` 之后 8 小时，`daily` 26 小时，见 `config/settings.yaml` 的 `signals`） |
| `mode` | 文本 | `live` 是实时研判当场写入的；`replay` 是回放产生的。执行侧只读 `live` |
| `schema_version` | 整数 | 字段版本，当前为 1 |
| `model_id` | 文本 | 研判实际使用的模型 |
| `prompt_version` | 文本 | 提示词和量表的版本 |
| `run_id` | 文本 | 研判编号，同一次研判的各周期共用 |
| `created_at` | UTC 时间 | 这一行写入的时刻，总是不早于 `as_of`，实时行最多晚 1 小时 |

## 3. 读取规则

1. **只读 `mode = live`。** 回放行是研究用的，不是当时真实给出的信号。
2. **取最新一次研判。** 对每个 `(instrument, kind)`，取 `created_at` 不晚于当前时刻、`as_of` 最大的那次研判，再按 `horizon` 取对应的行。
3. **从下一根 K 线开始用。** 一行信号最早只能在 `created_at` 之后开盘的第一根 K 线上使用，不能用在 `created_at` 所在的那根 K 线上。用 `as_of` 判断会早用几分钟，回测和实盘就对不上了。
4. **过期即失效。** 当前时刻晚于 `valid_until`，说明研究侧已经停止产出（采集或研判出了故障）。此时不要按这行信号开新仓，持仓按执行侧自己的风控处理，并报警。
5. **行不会被修改。** 已写入的行永远不变。判断变了会以新的 `as_of` 写入新的一次研判。
6. **时间换算。** 表里全是 UTC。要和 MT5 的 K 线对齐，请用本地 agent 实测记录的服务器时间偏移换算（见 `docs/broker-export.md` 第 4 节），不要假设固定时区。
7. **选用哪种 `kind` 由策略决定。** 阶段 4 的回测会比较 `rolling`、`daily` 和 `bottom_up`，结论出来前，执行侧可以只记录不交易。

取某个标的、某种信号的最新实时研判：

```sql
SELECT *
FROM signal_table
WHERE mode = 'live' AND instrument = 'BTC' AND kind = 'rolling'
  AND run_id = (
      SELECT run_id FROM signal_table
      WHERE mode = 'live' AND instrument = 'BTC' AND kind = 'rolling'
        AND created_at <= :now_utc
      ORDER BY as_of DESC, created_at DESC
      LIMIT 1
  )
ORDER BY horizon;
```

## 4. CSV 示例

```
as_of,instrument,kind,horizon,score,conviction,event_risk,regime,valid_until,mode,schema_version,model_id,prompt_version,run_id,created_at
2026-12-09T08:00:00.000Z,BTC,rolling,1d,0.35,0.6,0.4,macro,2026-12-09T16:00:00.000Z,live,1,claude-opus-5-5,synth-rolling-v1,3f2a9c0d1e4b5a6c7d8e,2026-12-09T08:03:12.481Z
2026-12-09T08:00:00.000Z,BTC,rolling,1w,0.2,0.5,0.4,macro,2026-12-09T16:00:00.000Z,live,1,claude-opus-5-5,synth-rolling-v1,3f2a9c0d1e4b5a6c7d8e,2026-12-09T08:03:12.481Z
2026-12-09T08:00:00.000Z,BTC,rolling,1m,0.1,0.4,0.4,macro,2026-12-09T16:00:00.000Z,live,1,claude-opus-5-5,synth-rolling-v1,3f2a9c0d1e4b5a6c7d8e,2026-12-09T08:03:12.481Z
```

读 CSV 时请一次读完立即关闭文件。Windows 上研究侧替换文件时若遇到文件被占用会短暂重试，长时间占用会导致这次导出失败（下次研判会再导出）。

## 5. 研究侧写入时做的检查

这些检查在写入时强制执行，不满足就拒绝写入：

- `score` 在 −1 至 1 之间，`conviction`、`event_risk` 在 0 至 1 之间；
- `valid_until` 晚于 `as_of`；
- 输入中最晚的首见时间不晚于 `as_of`（防前视）；
- `mode = live` 的行，写入时刻必须在 `as_of` 之后 1 小时以内，否则它就是回放，不能自称实时；
- 两张底表 `signal_runs` 和 `signals` 有触发器，禁止 UPDATE 和 DELETE。
