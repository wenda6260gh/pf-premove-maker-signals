# PF BTC 5m 做市防御信号全景研究（Pre-move Study）

Polymarket BTC up/down 5 分钟市场的 CEX 侧跳跃预警系统研究：信号挖掘 → 分层防御栈 → 样本内外验证 → PnL 反事实回测。

**给 Nicole 的导读**：直接打开 [`report/premove_signals_report.html`](report/premove_signals_report.html)（自包含单文件，浏览器打开即可）。
**v2 勘误（重要）**：v1 的方向会计有误（用 tside 推断 maker 方向，而该市场大量原子双边成交中 tside 不代表 maker 方向；正确字段是 mside），v1 的全部 maker-PnL 结论作废。v2 修正后：
① 信号栈结论不变且不受影响的（挖掘/分层栈/样本外稳定）；
② 两大 maker 本身在盈亏线上方：QB 结算 +$2.3k/天(dev)，Emos 做市腿 ≈ -$1k/天接近打平；
③ **防御栈单边版（只撤受威胁侧）对两家一致正贡献 +$0.5~0.9k/天（Emos dev 砍掉 66% 做市腿亏损），双边毛毯伤 informed maker——deploy 必须单边**。
勘误详情与字段验证方法见报告头部红色 errata 框。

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
3. 派生单位要核对量纲（books25 特征 mid 已 ×100 为分，mom/label 再 ×100 = 全线放大 100 倍，base 率假值 63%；修后 P(≥10¢)=3.2%）。
4. 合并均值会制造伪发现（k_ti30"反向"、14-16h"高 lift"均是）——永远看逐日稳定性。
4. 链上成交的方向字段必须用价格距离验证（|px−mid_up| vs |px−(1−mid_up)|）；原子双边结构里 tside 不是 maker 方向（mside 才是）。

*研究周期 2026-12-06 ~ 12-08。前置报告：pf_queue_race_report_20261207（盘中做市判死，盘前锁对为唯一幸存者）。*

## v3: PF books25 全量盘口信号（2026-12-08，"用 PF 自己的订单簿找逆选防御"）

动机：guard 只减损不扭亏（CEX 栈 +$0.4~0.6k/天 vs 基线 -$3k/天），用户要求用 PF 全量盘口变化找新防御。
数据：books25 全量 25 档 Up 簿（Mac `/Volumes/ARCHIVE/scratch/queue_race/trackB/books25/`，81 天，~12 更新/秒）
→ `code/pf25_features.py` 抽 1s 特征（staleness>3s NaN；价格类单位=分）：mid/spr/microdev/obi1-5/near-depth/
L1sz/1s 差分/mom1/mom5/thru(L1 穿透)/flow(L1 缩量代理)/age + 前向 2s/5s 标签。挖 18 天
（DEV=8-10 月 12d，HOLDOUT=11 月 5d+12/01），lift 按 (day×30s 秒段) cell 基率（吸收 slot 内 gamma 递增）。

**结论：PF 簿有真实独立信号，但作为 1s 级 pull 触发器边际价值小**
- **明星 pf_sprx5**（PF 价差≥5×日中位）：dev lift 2.5-3.7×，holdout 7.1×，all-regime 5.6×，38-89 警报/天，
  prec 38%。机制=其他 maker 跳前撤单（与 CEX sprx3 同源，在 PF 簿上更强）。pf_sprx3：holdout 3.4-4.2×，175/天。
- pf_mom（PF mid 动量=move in progress）：dev 2.1-3.5×，holdout 2.3-3.0×，中等。
- 弱/不稳：depletion/dnear/thru（机制对但 1s 粒度 lift 仅 2-2.6×）、flow、obi level；mom5_rev 是 12/01 行情产物。
- 共烧（12/01，±10s）：T5 65% 被 CEX 覆盖；**方向一致率仅 40-54%**——PF 簿信号是 any-dir 威胁而非方向预测；
  未覆盖的 T5 警报 prec10 仍 44%（n=18）。
- `code/guard_sim2.py`（288 slots）：基线 -$2,994/天；CEX 双边 +$560；CEX 单边 +$369；**PF 单边 +$189，
  PF 双边 +$247**；CEX+PF 单边 +$549（≈CEX 双边 +$0 增量）。逐笔分解：PF 覆盖 11.3% 成交但专挑坏成交
  （mo -0.618 vs 未覆盖 -0.282/股）；两栈合计覆盖 54%，未覆盖仍 -0.443/股；尾部（mo≤-$1）覆盖 50.7%。
- 含义：① PF 信号单用只值基线的 6-8%，叠 CEX 无增量（CEX 快 0.55s 看到同一事件）；② 剩余 ~46% 成交逆选
  是结构性 sub-jump drift，jump 通道信号无解（与 forensic 一致）；③ 下一步杠杆在 age guard / 宽度库存
  控制 / 100ms 动作粒度，与"加信号"正交。

数据产物：`data/pf25_mine.csv`（逐日逐信号）、`data/pf25_summary.csv`（DEV/HOLDOUT 汇总+star 标记）、
`data/guard_sim2_20261201.json`（6 配置）、`data/pf_joint_out.txt`（共烧）、`data/pf_fill_cov_out.txt`（逐笔覆盖）。
