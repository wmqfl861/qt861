# MT5 一侧需要导出的数据（给本地 agent）

研究侧不连接 MT5。本地 agent 从 MT5 导出文件，放进数据目录下的两个投放文件夹，研究侧定时导入：

| 投放文件夹 | 内容 | 导入命令 |
| --- | --- | --- |
| `<数据目录>/imports/calendar/` | 经济日历 | `qt861 macro calendar`（定时运行时每 10 分钟自动执行） |
| `<数据目录>/imports/broker/` | 经纪商 K 线、tick、品种规格、服务器时间 | `qt861 market import-broker`，之后 `qt861 market calibrate` |

文件统一用 UTF-8、逗号分隔、首行是列名。导入成功的文件会移到同目录的 `imported/<时间戳>/` 下（`server_time.csv` 除外，它留在原处继续追加）。导入失败的文件逐个隔离到 `imported/failed/<时间戳>/`，旁边的 `<文件名>.error.txt` 写明原因，其余文件照常导入；改好之后把它放回投放文件夹即可重新导入。

agent 写文件时请先用临时文件名（例如 `.tmp` 结尾，研究侧不认这种文件），写完再改成正式文件名，避免研究侧读到写了一半的文件。研究侧也会丢弃缺列、价格为空或时间明显不合理的行（例如写了一半变成 1970 年的时间）。

## 1. 服务器时间（最重要）

MT5 返回的 K 线、tick、日历时间都是**经纪商服务器时间**，不是 UTC，不论 Python 文档怎么写。研究侧把所有时间换成 UTC，需要知道服务器时间和 UTC 的差。

做法分两部分：

1. 在 `config/settings.yaml` 的 `broker.server_tz` 写明经纪商的规则：
   - `ny_close`：纽约时间加 7 小时，即冬令 UTC+2、夏令 UTC+3，跟美国夏令时同步切换。大多数 MT5 经纪商是这种；
   - 固定偏移，例如 `+02:00`；
   - 时区名，例如 `Europe/Athens`（按欧洲夏令时切换，和美国的切换日期差两三周）。
2. 本地 agent 每小时往 `imports/broker/server_time.csv` 追加一行实测值，研究侧每次导入都会拿它和规则对照，**不一致就拒绝导入**，因为差一小时会让所有 K 线错位。对照只用和这份文件时段相关的测量（文件时段前后 2 天内的，以及最近 7 天的），所以很久以前一条异常的测量不会挡住其他月份的导入；规则切换前后 48 小时内的测量允许落在切换前或切换后的偏移上。经济日历里用 `time_server` 的文件也按同样的方法核对。

`server_time.csv` 的列：

| 列 | 必填 | 说明 |
| --- | --- | --- |
| `measured_at_utc` | 是 | 测量时刻的 UTC 时间，ISO 格式，例如 `2026-12-09T08:00:00Z`。电脑时钟需要开 NTP 自动校时 |
| `server_epoch` | 是 | 同一时刻的服务器时间，以秒计的 Unix 时间戳（服务器时间当作 UTC 编码，MT5 的惯例）。最好用 MQL5 的 `TimeTradeServer()`；用 Python 时可以取一个正在交易的品种的 `mt5.symbol_info_tick(symbol).time` |
| `symbol` | 否 | 用 tick 测量时所用的品种 |

用 tick 时间测量时，如果该品种很久没有报价（例如外汇周末），测出的偏差不是半小时的整数倍，研究侧会把这一行当作过时数据忽略。比特币这类周末也交易的品种最适合拿来测量。

## 2. 经纪商 K 线：`<品种>_M1_<任意后缀>.csv`

例如 `BTCUSD_M1_2026-06_2026-12.csv`。品种名要和 `config/instruments/BTC.yaml` 里的 `broker.symbol` 一致（请 agent 把真实品种名填进去，当前是占位的 `BTCUSD`）。

| 列 | 说明 |
| --- | --- |
| `time` | K 线开盘时间，服务器时间。可以是 `copy_rates_range` 原样返回的秒级时间戳，也可以是 `2026.12.09 10:00` 或 `2026-12-09 10:00:00` 这样的文本 |
| `open`、`high`、`low`、`close` | 价格（MT5 的 K 线按 Bid 价生成） |
| `tick_volume` | 报价跳动次数 |
| `spread` | 该 K 线的点差，单位是点（point） |
| `real_volume` | 真实成交量，差价合约通常为 0 |

Python 示例：

```python
import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime

mt5.initialize()
rates = mt5.copy_rates_range("BTCUSD", mt5.TIMEFRAME_M1, datetime(2026, 5, 30), datetime(2026, 12, 10))
pd.DataFrame(rates).to_csv("BTCUSD_M1_2026-06_2026-12.csv", index=False)
```

要点：

- 计划要求至少 **6 个月**的 1 分钟 K 线。终端只给图表可见范围内的历史，先把「工具 → 选项 → 图表 → 图表最大柱数」调到不限，并在图表上把历史拉到足够远，或者分月多次导出。
- 起止时间前后各多导一天，裁剪交给研究侧做。
- 同一段时间重复导出没关系，研究侧按时间去重，后导入的覆盖先导入的。

## 3. 经纪商 tick：`<品种>_ticks_<任意后缀>.csv`

| 列 | 说明 |
| --- | --- |
| `time_msc` | 毫秒级服务器时间戳（`copy_ticks_range` 原样返回的值） |
| `bid`、`ask` | 必填 |
| `last`、`volume`、`flags`、`volume_real` | 可选 |

```python
ticks = mt5.copy_ticks_range("BTCUSD", datetime(2026, 11, 1), datetime(2026, 12, 1), mt5.COPY_TICKS_ALL)
pd.DataFrame(ticks).to_csv("BTCUSD_ticks_2026-11.csv", index=False)
```

tick 文件很大，请按月分文件导出。至少覆盖最近 1 个月，最好和 K 线一样覆盖 6 个月。

## 4. 品种规格：`<品种>_spec.json`

`mt5.symbol_info(symbol)._asdict()` 原样存成 JSON 即可。研究侧要用到 `point`、`digits`、`trade_contract_size`、`trade_tick_size`、`trade_tick_value`、`volume_min`、`volume_step`、`swap_long`、`swap_short`、`swap_mode` 和交易时段。规格变了就重新导出一份，研究侧保留每一次的记录。

## 5. 经济日历：`imports/calendar/*.csv`

用 MQL5 的 `CalendarValueHistory`、`CalendarEventById`、`CalendarCountryById` 导出，每行是一次数据发布。

| 列 | 必填 | 说明 |
| --- | --- | --- |
| `value_id` | 是 | `MqlCalendarValue.id`，研究侧按它去重和更新 |
| `event_name` | 是 | `MqlCalendarEvent.name` |
| `time_utc` 或 `time_server` | 二选一 | 发布时间。MT5 日历用的是服务器时间：可以由 agent 换成 UTC 后写 `time_utc`，也可以把原始值写进 `time_server`，由研究侧用第 1 节的规则换算，并和 `server_time.csv` 的实测值核对（没有可核对的实测值时拒绝导入） |
| `event_id`、`event_code` | 否 | 事件编号和代码 |
| `country_code`、`currency` | 否 | 例如 `US`、`USD`。比特币目前只关注 `USD` |
| `importance` | 否 | 0 至 3，或 `none`、`low`、`moderate`、`high` |
| `period`、`revision` | 否 | 统计期和修订次数 |
| `actual`、`forecast`、`previous`、`revised_previous` | 否 | 已按小数换算好的数值（用 `GetActualValue()` 这类方法，而不是 ppm 原值）。未发布时留空 |
| `unit`、`multiplier` | 否 | 单位和倍数 |

建议 agent 每 10 分钟导出一次「过去 2 天到未来 14 天」的数据。研究侧把首次导入时间当作这条日程被知道的时间，所以要尽早、持续地导出。

历史日历（事后一次性补导的过去数据）请用 `qt861 macro calendar --history` 导入：这种数据没有真实的首见时间，研究侧按「事件前 7 天已知日程、事件后 5 分钟已知结果」来估计，回放时不会提前用到。

## 6. 导入后检查

```
qt861 market import-broker      # 换算时间并入库，服务器时间不一致会报错停止
qt861 market calibrate          # 价差与基差模型，结果在 market/broker/calibration/BTC.json
qt861 market status             # 各数据序列的覆盖范围
```

`calibrate` 会计算经纪商价格和交易所价格的收益相关性在不同时间错位下的大小。正常情况下相关性在错位 0 分钟处最高；如果在 60 分钟处最高，说明服务器时间规则错了一小时，命令会提示检查 `broker.server_tz`。
