# PF BTC 5m 做市防御信号全景研究（Pre-move Study）

Polymarket BTC up/down 5 分钟市场的 CEX 侧跳跃预警系统研究：信号挖掘 → 分层防御栈 → 样本内外验证 → PnL 反事实回测。

**给 Nicole 的导读**：直接打开 [`report/premove_signals_report.html`](report/premove_signals_report.html)（自包含单文件，浏览器打开即可）。
核心结论：**信号是真的（样本外不衰减），但对盘中做市 PnL 的净改善微薄（每天 ~$0~1.8k，对 QB 每天 -$5~-8k 的流血），根因是逆选住在尾部且主战场错配**——与 queue-race 终局报告"盘中逆选是结构性的"互洽。

## 目录

- `report/` — 终局汇总报告（自包含 HTML，含每个信号的详细定义/动机/参数/效果数字/判定）
- `code/` — 全部研究脚本（挖掘 / 栈评估 / 警报导出 / PnL 反事实 / 取证）
- `data/` — 评估产物摘要（CSV + 警报 npz，3.4MB；原始行情 ~100GB 不在仓库）
- `notes/premove_README.md` — 逐日研究日志（原始记录，含被推翻的中间结论）

## 评估口径（全仓库统一）

| 常量 | 值 | 含义 |
|---|---|---|
| BINW | 0.1s | bin 宽度 |
| W | 20 bins | 前向窗口 = 2s |
| THRS | $12 / $20 | 靶子：未来 2s 最大同向移动 |
| SUP | 50 bins | 警报抑制 5s |
| quiet | 60s RV < 当日中位 | regime 划分（基率 $12: 1.5%，all: 11.4%） |
| SPOT_SHIFT / PM2PERP | +50ms / +550ms | 现货 / PF 流的时钟对齐 |
| MAXSTALE | 3s | bin 新鲜度上限，超过记 NaN（掉线剔除） |
| DEV / HOLDOUT | 11/24-11/30 / 12/01-12/07 | 样本内外切分 |

## 复现

脚本按轮次命名：`mine_signals.py`/`top_signals.py`（原始挖掘）→ `extra_signals.py`/`extra2_signals.py`（Hawkes/OBI/动量反转补挖）→ `stack_eval3.py`（分层栈 DEV/HOLDOUT）→ `alerts_dump*.py`（警报导出）→ `pnl_stack2.py`/`pnl_sided.py`（PnL 反事实）。原始数据依赖 Mac `~/trading/data/raw/`（BN perp/spot 5 档、OKX swap+trades、PF updown obi/trades）与链上 fills（/Volumes/ARCHIVE/scratch/obi_tlx/fills）。

## 数据质量教训（复用前必读）

1. BN perp depth recorder ~70% 重复时间戳、只存变化档（L2-L5 列是 artifact）——任何派生列先验证更新语义。
2. 采样必须做 staleness 过滤（bin 时间 − 最后行时间 > 3s 记 NaN）；gl() 前向填充会把掉线伪装成"盘口冻结"。
3. 合并均值会制造伪发现（k_ti30"反向"、14-16h"高 lift"均是）——永远看逐日稳定性。

*研究周期 2026-12-06 ~ 12-08。前置报告：pf_queue_race_report_20261207（盘中做市判死，盘前锁对为唯一幸存者）。*
