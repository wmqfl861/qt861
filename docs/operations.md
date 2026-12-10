# 部署与日常操作（Windows）

本文是在那台常开的 Windows 电脑（和 MT5 同一台）上安装、运行和维护 qt861 的步骤。系统结构见 [architecture.md](architecture.md)，MT5 一侧的导出见 [broker-export.md](broker-export.md)，信号表读法见 [signal-table.md](signal-table.md)。

下面的命令在 PowerShell 里运行。路径以代码放在 `C:\qt861`、数据放在 `C:\qt861-data` 为例，可以换成别的位置。

## 1. 安装

1. 电脑设置：关闭睡眠和休眠（设置 → 系统 → 电源），开启自动校时（设置 → 时间和语言 → 自动设置时间）。时钟不准会让首见时间和服务器时间偏移都出错。
2. 安装 Python 3.12 或 3.13（python.org 的安装包，勾选「Add python.exe to PATH」）和 Git。
3. 取代码并安装：

   ```powershell
   git clone https://github.com/wmqfl861/qt861.git C:\qt861
   cd C:\qt861
   py -3.13 -m venv .venv
   .venv\Scripts\python -m pip install --upgrade pip
   .venv\Scripts\python -m pip install -e .
   ```

4. 建数据目录，并让以后打开的窗口都默认用它：

   ```powershell
   [Environment]::SetEnvironmentVariable("QT861_DATA_DIR", "C:\qt861-data", "User")
   $env:QT861_DATA_DIR = "C:\qt861-data"
   .venv\Scripts\qt861 init
   ```

   之后的命令都写成 `qt861 …`，指的是 `C:\qt861\.venv\Scripts\qt861.exe`。可以先运行 `.venv\Scripts\Activate.ps1` 激活环境，就能直接打 `qt861`。

## 2. 密钥

把仓库里的 `.env.example` 复制成 `C:\qt861-data\.env`，填入：

| 变量 | 用途 | 从哪里来 |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | AI 研判 | 见下文 |
| `X_BEARER_TOKEN` | X 关注名单的实时采集和历史补采 | X 开发者平台（developer.x.com）里应用的 Bearer Token |
| `FRED_API_KEY` | 美国宏观数据 | 在 fred.stlouisfed.org 注册后免费申请 |
| `CFTC_APP_TOKEN` | 可选，CFTC 接口的限流更宽松 | data.cftc.gov 的 Socrata app token |
| `QT861_USER_AGENT` | 可选。sec.gov 要求自动访问的程序在 User-Agent 里写联系方式；它的源返回 403 时再填 | 例如 `qt861 research contact@example.com` |

Anthropic 的凭据有两种：

- **浏览器登录**：在这台电脑上运行 `ant auth login`（Windows 版 `ant` 在 github.com/anthropics/anthropic-cli/releases 下载），在打开的网页里批准即可，不用创建密钥，程序会自动读取。适合手动试用命令。但这个登录几周后会过期，常驻运行会因此中断。
- **API 密钥**：常驻运行请用这种。在 platform.claude.com/settings/keys 创建，写进 `.env` 的 `ANTHROPIC_API_KEY`。设了密钥以后它优先于浏览器登录。

如果这台电脑上也在用 Claude Code：做过 `ant auth login` 之后，若 Claude Code 提示它自己的 `/login` 快过期或已过期，请先在 Claude Code 里重新 `/login`，否则它可能不经询问改用 `ant` 的登录，费用记到 Console 组织。

`.env` 不会进 git。多人共用这台电脑时，把 `C:\qt861-data` 的权限收紧到自己的账号。

### 改用智谱 GLM-5.4

AI 调用默认发给 Anthropic。要改用智谱的 GLM-5.4（走它兼容 Anthropic Messages 协议的接口），设下面四个环境变量，写进 `.env` 或系统的环境变量都可以：

| 变量 | 值 |
| --- | --- |
| `QT861_AI_BASE_URL` | `https://open.bigmodel.cn/api/anthropic` |
| `QT861_AI_API_KEY` | 智谱开放平台（open.bigmodel.cn）的 API Key |
| `QT861_AI_MODEL` | `glm-5.4` |
| `QT861_AI_EFFORT` | `max` |

- `QT861_AI_MODEL` 替换所有角色的模型（新闻抽取、每 4 小时研判、每日研判、叙事线），`QT861_AI_EFFORT` 替换所有角色的思考等级（`low`、`medium`、`high`、`xhigh`、`max`）。不设时用 `config/settings.yaml` 里各角色自己的模型和等级。
- GLM-5.4 总是思考，不能关掉，默认等级就是 `max`；等级是 `max` 时程序不另外发送这个参数。
- 设了 `QT861_AI_BASE_URL` 就必须设 `QT861_AI_API_KEY`：程序不会把 Anthropic 的密钥发给其他服务。
- 每个模型只发给自己的服务商。设了智谱的地址、模型却还是 `claude-...` 时，程序拒绝调用：智谱可能用自己的模型以 Claude 的名字回答，费用和回测的干净窗口都会算错。改完运行 `qt861 doctor`，它显示调用发往哪里、每个角色用哪个模型和等级，配置不对时打印 `AI config ERROR` 并以非零状态退出。
- 智谱的兼容接口不支持用 JSON schema 约束输出（实测发了也被忽略），所以程序把 schema 写进系统提示词。GLM-5.4 大约一成的回答有小毛病：中文里用了直引号 `"`，或者最后漏了收尾的引号。程序读的时候会修好这两种；修不好的回答和缺少必填内容的回答记为一次失败。
- `max` 等级思考很长，思考的 token 也算在输出上限里：叙事线更新和研判的上限从 32000 放宽到 64000 token（GLM-5.4 最多能输出 128K）。实测每条新闻抽取约 15 秒，一次研判约 2 分钟，叙事线更新可能要 6 分钟以上。
- 智谱按账户限制并发请求，实测同时发 6 个请求时返回 429。程序最多同时发 4 个，遇到 429 会自动等待后重试。
- 智谱的兼容接口没有批处理：`ai extract --start` 和 `backtest replay` 自动改成逐条调用，按全价算。
- 费用：GLM-5.4 每百万 token 输入 8 元、输出 28 元、缓存命中 2 元（2026-12-10 的价目），按 1 美元 = 6.7073 元换算后计入每日上限 `ai.daily_budget_usd`（默认 12 美元，约 80 元）。思考的 token 按输出计费，`max` 等级用得多。
- 回测：GLM-5.4 没有公布训练数据的截止日期，程序按发布日 2026-11-23 算，所以它跑的回放都算「受污染」，结果只能当上限参考。干净窗口回放用的是 Claude 旧模型，要先去掉 `QT861_AI_BASE_URL`，改回 Anthropic。
- 用的是 GLM Coding Plan 套餐的密钥时，先确认套餐允许编程工具以外的程序调用；按量付费的 API Key 没有这个问题。

## 3. 检查

```powershell
qt861 doctor           # 配置、密钥是否齐全、各网站能否访问
qt861 collect check    # 每个新闻源抓一次，不存储，打印结果
qt861 x lookup         # 把 X 关注名单里的用户名解析成账号 ID，报告不存在的账号
```

- `doctor` 把 HTTP 451 和 403 标为 `BLOCKED`，并在最后列出不能用的网站，有这类网站时以非零状态退出；429 标为 `rate limited`，是暂时的，单独列出，不影响退出状态。Binance 返回 451 或 403，说明所在地区被 Binance 限制，需要换网络出口。
- `doctor` 显示 AI 调用发往哪里（默认 Anthropic），以及每个角色的模型和思考等级；改用其他服务时，网络检查里探测的是那个服务的地址。
- 设了 `FRED_API_KEY` 时，`doctor` 带着密钥探测 FRED：`reachable (key accepted)` 表示密钥可用，`KEY REJECTED` 表示密钥无效（输出里不会出现密钥本身）。没设密钥时 FRED 显示 400 `asks for a key`，属正常。
- `collect check` 里失败的源，先看 `config/sources.yaml` 里它的 `verified` 和 `note`。CoinDesk 和 SEC 诉讼公告在云端被拦（429、403），以这里的结果为准；BlockBeats 已停用。没有密钥的源（没有 `X_BEARER_TOKEN` 时的 X）显示为 `SKIP`。
- 关注名单里的用户名是按记忆列的，`x lookup` 报告不存在的，在 `config/watchlists/btc_x.yaml` 里改正或删掉。`x lookup` 会记下每个账号的编号（`news\x_accounts.json`），常驻调度每 7 天再查一次（每个账号约 0.010 美元）：账号改名后按旧用户名查不到帖子，也不会报错，这时日志和 `qt861 status` 里会出现 `RENAMED @旧名 -> @新名`，到关注名单里改成新名字。

## 4. 历史数据（一次性）

按顺序做，都可以中断后重跑，已经下载的部分会跳过。

```powershell
# 行情：Binance 公开归档（现货 1 分钟 K 线从 2017-08，永续从 2020-01，资金费率、持仓量和多空比）
qt861 market download
# 隐含波动率指数（Deribit DVOL，2021 年起）和 Coinbase 美元参考价
qt861 market backfill --source deribit --start 2021-04-01
qt861 market backfill --source coinbase --start 2020-01-01
# 宏观：FRED 序列的全部历史版本、CFTC 持仓报告
qt861 macro fred
qt861 macro cftc
# 看各数据序列的覆盖情况
qt861 market status
```

`macro fred` 第一次下载每个序列的全部历史版本。FRED 一次请求最多覆盖 2000 个版本日，日度序列（DFF、DGS10 等）有 5000 多个，所以程序先取版本日列表，再分段下载、合并。之后再运行只取最新一个已存版本日以来的数据；加 `--full` 全部重新下载。某个序列失败时，其余序列照常下载，最后列出失败的序列并以非零状态退出；常驻运行里的 fred 任务也一样，`qt861 status` 里写出失败的序列。

经纪商数据：让本地 agent 按 broker-export.md 导出至少 6 个月的 1 分钟 K 线、tick、品种规格，并开始每小时记录服务器时间，然后：

```powershell
qt861 market import-broker
qt861 market calibrate     # 经纪商报价和交易所价格的点差、基差，回测用它作成本
```

历史资讯（回测要用）：

```powershell
# GDELT 新闻索引。先试一天，确认能取回历史：
qt861 collect backfill-gdelt --start 2025-09-01 --end 2025-09-02
qt861 collect backfill-gdelt --start 2024-11-01 --end 2026-12-01
# X 核心账号 2 年历史。不加 --yes 只打印预计花费：
qt861 x backfill --core --start 2024-11-01 --end 2026-12-01
qt861 x backfill --core --start 2024-11-01 --end 2026-12-01 --yes
```

GDELT 官方说明 DOC 2.0 接口可以检索 2017 年以来的报道；也有第三方文档说只有最近 3 个月，所以先用一天试。补采的资讯没有真实首见时间，回测按发布时间加 15 分钟算它可见。

X 历史下载中途停下（达到 `--max-posts` 上限、断网或出错）后，用同样的 `--start`、`--end` 再运行一次，会从停下的地方接着下载；已经下完的部分不会再读，也不会再付费。换了起止日期就是新的下载。

## 5. 常驻运行

先手动跑一遍所有任务，确认配置无误（`--no-model` 不调用模型，不花钱）：

```powershell
qt861 run --once --no-model
qt861 status
```

`run --once` 把每个任务跑一次，也把每个新闻源抓一次并存储（和 `collect once` 一样）。任何一个行情序列或新闻源失败，对应的任务就记为失败，`qt861 status` 里写出失败的名称和 HTTP 状态；所以主价格源被拦这类问题不会藏在“2/3 成功”后面。

`run --once` 里的研判是**测试研判**（花费和实盘一起计入每日上限 `ai.daily_budget_usd`）：它们写在 `数据目录\check\` 下单独的信号库里（运行标签 `check`），不进实盘信号表，也不导出给 EA。实盘信号表只追加、删不掉；实盘行只来自调度器和下面的 `ai cycle --live`，两者都只在排定的研判时刻做研判，所以任何检查都不会留下非整点的实盘行。

再试一次真正的模型研判（花费约 1 美元），同样是测试研判：

```powershell
qt861 ai cycle --kind rolling
qt861 signals show --check
```

确实需要手动补一次实盘研判时（例如调度器停了，刚错过一个整点），加 `--live`：它只做最近一个整点时刻的研判，并且只在该时刻之后 50 分钟内可以运行，已经写过的不会重写。

```powershell
qt861 ai cycle --kind rolling --live
```

`数据目录\check\` 可以随时删除。

然后注册开机自动运行的计划任务（在「以管理员身份运行」的 PowerShell 里）：

```powershell
cd C:\qt861
powershell -ExecutionPolicy Bypass -File scripts\windows\install-task.ps1 -DataDir C:\qt861-data
Start-ScheduledTask -TaskName qt861
```

这个任务开机就启动（不用登录），以当前用户身份在后台运行 `scripts\windows\run-forever.cmd`，它让 `qt861 run` 一直运行，程序退出后一分钟自动重启。停止：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\windows\stop-task.ps1
```

不想用计划任务时，也可以在一个一直开着的窗口里直接运行 `qt861 run`，Ctrl+C 停止。

## 6. 日常查看

| 想知道 | 命令或位置 |
| --- | --- |
| 各任务最近一次运行是否成功、下次什么时候 | `qt861 status` |
| 各新闻源是否健康、是否连续 7 天没有漏采（计划里的上线门槛；没有密钥、这台电脑不采集的源不计入，单独列出） | `qt861 collect status` |
| 最新的信号 | `qt861 signals show` |
| 当天和最近的模型花费 | `qt861 ai spend --days 7` |
| 中文日报 | `C:\qt861-data\briefings\BTC\latest.md`，或 `qt861 ai brief` |
| 当前的全局状态、叙事线、近期事件 | `qt861 ai state`、`qt861 ai threads`、`qt861 ai events` |
| 某次研判模型看到了什么、回答了什么 | `qt861 ai audit --kind rolling`（加 `--input` 看输入） |
| 日志 | `C:\qt861-data\logs\qt861.log`（常驻调度）；手动运行的命令写 `qt861-cli.log`；程序崩溃的记录在 `run-console.log` |

日报设置在 `config/settings.yaml` 的 `briefing`：`timezone` 让日报在 UTC 旁边显示本地时间（例如 `Asia/Shanghai`），`copy_to` 把每份日报再复制到别的文件夹（例如一个同步到手机的网盘文件夹）。

花费上限：`ai.daily_budget_usd`（默认每天 12 美元）。到了上限，当天剩下的研判只写代码信号，第二天恢复。

## 7. 把信号交给 MT5

每次研判后程序会重写 `C:\qt861-data\signals\signal_table.csv`。要让 EA 直接读，在 `config/settings.yaml` 的 `signals.export_paths` 里加上 MT5 公共文件夹，例如：

```yaml
signals:
  export_paths: ["C:/Users/<用户名>/AppData/Roaming/MetaQuotes/Terminal/Common/Files/qt861/signal_table.csv"]
```

读取规则（只读 `mode = live`、从写入时刻之后的下一根 K 线开始用、过期即失效）见 signal-table.md。在回测通过之前，建议执行侧只记录信号、不交易。

## 8. 备份

在 `config/settings.yaml` 设 `backup.folder`（另一块硬盘或网盘同步文件夹，不能在数据目录里面），程序每天 01:00 UTC 把资讯库、研究库、信号表、宏观数据和日报复制到 `<备份文件夹>\<日期>\`，保留最近 7 份。也可以随时手动备份：

```powershell
qt861 backup --to D:\qt861-backup
```

恢复：停止计划任务，把备份里的 `news\news.db`、`research\research.db`、`signals\signals.db` 复制回数据目录对应位置（同时删掉数据目录里同名的 `-wal`、`-shm` 文件），再启动。行情数据不备份，丢了用第 4 节的命令重新下载。

## 9. 回测

先看[系统结构](architecture.md)第 5 节了解两种回放。每个回放命令不加 `--yes` 只打印预计花费，加 `--budget` 可以设花费上限，中断后用同样的名称再运行会接着跑。

建议顺序：

1. **补齐历史资讯**（第 4 节）。
2. **干净窗口、每日研判**，必须在 Opus 4.6 退役（最早 2027-02-05）之前跑完：

   ```powershell
   qt861 backtest replay --label clean-daily --kinds daily
   qt861 backtest replay --label clean-daily --kinds daily --budget 600 --yes
   qt861 backtest evaluate --label clean-daily
   ```

3. **全历史 2 年、当前模型**（结果只算上限）：

   ```powershell
   qt861 backtest replay --label full-2y --kinds daily --models live --start 2024-11-01 --allow-contaminated --budget 1300 --yes
   qt861 backtest evaluate --label full-2y
   ```

4. 预算允许时，再在较短的区间上回放每 4 小时的滚动研判（`--kinds rolling`）。

按现在的估算表（每次研判的主调用按写入提示缓存计价，即输入价的 1.25 倍），不算资讯抽取：干净窗口每日研判（2025-09-01 到 2026-12-10 约 465 次）约 600 美元；同一区间再加滚动研判约 2,480 美元；当前模型 2 年每日研判（约 730 次）约 1,360 美元。抽取用 Batches API 半价，具体花费取决于补采到的资讯条数，运行前会打印。

评估报告在 `C:\qt861-data\replays\<名称>\report.md`。看「是否通过」一节：只看 2026-08-01 起的留出期，信号相对价格基准的增量 t ≥ 2.24、在不重叠的决策上方向一致才算通过；留出期里决策太少时写「无法判断」。留出期的起点在 `settings.yaml` 的 `backtest.holdout_start`，不要为了让结果好看去挪它。实时记录积累几个月后，用 `qt861 backtest evaluate --live` 评估，它是唯一完全没有前视风险的样本。

## 10. 更新代码

```powershell
powershell -ExecutionPolicy Bypass -File scripts\windows\stop-task.ps1
cd C:\qt861
git pull
.venv\Scripts\python -m pip install -e .
qt861 run --once --no-model
Start-ScheduledTask -TaskName qt861
```

`run --once` 的研判是测试研判（见第 5 节），不会写进实盘信号表。

数据库带版本号，新代码和旧数据库不匹配时会直接报错，不会悄悄写坏数据。

## 11. 常见问题

- **`qt861 status` 里研判任务失败，信息含 401 或 authentication。** Anthropic 凭据无效或浏览器登录过期，见第 2 节，常驻运行请用 API 密钥。
- **实时信号写入被拒绝（日志里是 `that is a replay, not a live run`）。** 实时行只能在决策时刻之后 1 小时内写入。电脑卡住或停机超过 50 分钟，错过的研判不会补，这是故意的。
- **经纪商数据导入被拒绝。** 服务器时间规则（`broker.server_tz`）和 agent 实测的偏移不一致，见 broker-export.md 第 1 节。
- **CSV 导出失败。** EA 长时间占用 `signal_table.csv`。EA 应一次读完立即关闭文件，下次研判会重新导出。
- **某个新闻源一直失败。** `qt861 collect check --source <id>` 单独看它的错误；网站改版或停止提供 RSS 时，在 `config/sources.yaml` 里把它的 `enabled` 改成 `false`。
