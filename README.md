# qt861

比特币量化研究系统（结构上已为黄金、布伦特原油、标普 500 期货、美元主要货币对预留扩展）：

- **时点资讯库**：RSS、官方公告、BlockBeats 快讯、X 关注名单、GDELT，每条资讯都记录「首见时间」，回测只用当时已经能看到的资讯；
- **行情底座**：Binance 公开归档和实时同步、永续合约资金费率和持仓、Deribit 隐含波动率、美元参考价、FRED（含历史版本）、CFTC、MT5 导出的经纪商数据和经济日历；
- **AI 研判**：逐条抽取、事件聚类、叙事线、每 4 小时滚动研判和每日深度研判，输出 1 天、1 周、1 个月三个周期的方向分数，外加不用模型的代码信号；每天一份中文日报；
- **信号表**：研究侧和 MT5 执行侧之间唯一的接口，写入即冻结，带防前视检查；
- **回测**：用历史资讯按实时节奏回放整条管道，评估排名 IC、事件研究、分行情命中率，以及相对动量和资金费率基准的增量。

全部程序在一台常开的 Windows 电脑上用 `qt861 run` 一个进程运行。MT5 的连接和下单由本地 agent 负责，不在本仓库。

## 文档

| 文档 | 内容 |
| --- | --- |
| [docs/operations.md](docs/operations.md) | Windows 安装、密钥、历史数据下载、常驻运行、日常查看、备份、回测步骤 |
| [docs/architecture.md](docs/architecture.md) | 系统结构、数据目录、时间纪律、AI 管道、回放与评估、扩展到其他标的 |
| [docs/signal-table.md](docs/signal-table.md) | 信号表字段和读取规则（给 MT5 执行侧） |
| [docs/broker-export.md](docs/broker-export.md) | MT5 需要导出的数据（给本地 agent） |

## 快速开始

```powershell
git clone https://github.com/wmqfl861/qt861.git C:\qt861
cd C:\qt861
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -e .
.venv\Scripts\qt861 --data C:\qt861-data init
.venv\Scripts\qt861 --data C:\qt861-data doctor
```

然后按 [docs/operations.md](docs/operations.md) 填密钥、下载历史数据、注册开机运行。AI 默认用 Claude，也可以用环境变量改用智谱 GLM-5.4 等兼容 Anthropic 接口的服务，见 operations.md 的「改用智谱 GLM-5.4」。

## 常用命令

```
qt861 doctor                  配置、密钥、网络检查
qt861 collect check|status    新闻源试抓、健康状况
qt861 market download|sync|status|import-broker|calibrate
qt861 macro fred|cftc|calendar
qt861 run [--once] [--no-model]   常驻运行全部任务
qt861 status                  各任务最近运行情况
qt861 signals show|export     信号表
qt861 ai cycle|spend|state|threads|events|brief|audit
qt861 backtest replay|evaluate|list
qt861 backup --to <文件夹>
```

每个命令都有 `--help`。

## 当前状态

已完成计划的阶段 0 至 4 的代码，168 个自动测试通过。2026-12-10 在云端用真实数据源试跑了一遍（第一次没有任何密钥，之后加了 FRED 密钥）：

- **已经用真实数据验证**：Binance 公开归档的下载、校验和解析，以及在这批数据上的行情快照和回测评估；Coinbase、Kraken 实时 K 线和 Deribit DVOL 的同步与补采；CFTC 持仓报告；FRED 全部 11 个序列的历史版本（和 FRED 接口逐格核对过）；11 个 RSS 源（`config/sources.yaml` 里 `verified` 为 2026-12-10 的）；不调用模型的 `run --once`。
- **只用测试数据验证**：模型调用（用假的传输层，不花钱；改用智谱 GLM-5.4 的配置也一样，还没用真实密钥调用过）、X 接口、GDELT 的返回内容、Binance 实时接口（云端所在地区被 Binance 限制，返回 451）、MT5 导入，以及 Windows 上的计划任务脚本。第一次在那台 Windows 电脑上运行 `qt861 doctor`、`qt861 collect check`、`qt861 x lookup` 时会暴露这些接口的实际问题。
- **在云端被拦的源**：CoinDesk（机器人验证）、SEC 诉讼公告（403）和 GDELT（限流），要在那台电脑的网络上用 `qt861 collect check` 确认。
- **已停用**：BlockBeats 原来的开放接口失效了（域名解析不到），新的 Pro 接口要付费密钥，见 `config/sources.yaml` 里的说明。
- **X 关注名单**的 38 个用户名是按记忆列的，需要 `qt861 x lookup` 核对。

## 开发

```powershell
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
.venv\Scripts\ruff check src tests
```

测试不联网、不调用付费接口。本仓库是公开的：密钥只放在数据目录的 `.env` 里，`.gitignore` 已排除它，不要提交。
