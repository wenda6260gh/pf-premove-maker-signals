# Pre-move study (premove) — data alignment & first results

Day studied: 2026-12-01 (only day where books25 + BN ms + PF obi overlap cleanly).
Scripts: `~/trading/research/premove_study.py` (event extract), `premove_summary2/3.py`, `b25_*.py`.
Outputs: `~/trading/research/premove/` (events pickle, feat csv, hitrates csv, pngs).

## Stream inventory (Mac)
| stream | path | ts semantics | shift to perp clock |
|---|---|---|---|
| BN perp 5-level | ~/trading/data/raw/perp/BN_BTCUSDT_perp_*.parquet | exchange E | 0 (reference) |
| BN spot 5-level | ~/trading/data/raw/perp/BN_BTCUSDT_spot_*.parquet | **Mac LOCAL (bookTicker lacks E/T!)** | **+50 ms** |
| OKX swap | ~/trading/data/raw/perp/OKX_BTC-USDT-SWAP_*.parquet | OKX ts | 0 |
| OKX swap trades | ~/trading/data/raw/perp/OKX_BTC-USDT-SWAP_trades_*.parquet | OKX ts | 0 |
| PF 5m/15m obi+trades | ~/trading/data/raw/updown/{btc5m,btc15m}_{obi,trades}_*.parquet | PM CLOB server ts | **+550 ms** |
| PF books25 full depth | /Volumes/ARCHIVE/scratch/queue_race/trackB/books25/<day>/<slot>.parquet | PM clock (predict_fun) | +550 ms |
| PF fills (带地址) | /Volumes/ARCHIVE/scratch/obi_tlx/fills/ | chain ts | n/a |

## Measured alignment (12/1, xcorr 50ms bins, clean hrs 3-10)
- spot +50ms (corr 0.41 vs 0.18 unshifted). OKX 0ms (method control, corr>0.9).
- PF book effective lag vs BN: **p50 538ms / p90 1646ms** (event reaction, n=368) — speedbump+propagation, clock-skew component inseparable.
- After shifts: spot price discovery lags perp ~+150ms on event ETA xcorr; OKX simultaneous; PF prob +150ms beyond global shift.
- books25 verified same PM clock as PF obi (predict_fun ts = exchange ts).

## Coverage caveats (12/1)
- perp/spot: hrs 00-13 clean (92-100%), h2 170s stall; hrs 14-23 badly degraded (9-56%).
- PF obi: hrs 00-10 ~95%, hrs 11-23 30-48% (stalls 130-440s).
- **books25 is Up-token ONLY (no Down), size cols are strings (pd.to_numeric)**.
- **perp ti_30s/ti_300s are all ZERO** (bn_perp_depth_recorder has no trade feed). Use OKX trades for perp-side flow.
- Only 20261201 has all four streams. Other books25 days: 20261110, 20261120 (no BN ms recording then).

## Key findings (616 events, perp jumps ≥$12/1s ≈2bp, 03-10UTC)
Hit rates event vs baseline (2s pre-window, dir-aligned):
- perp L1 move-side drain>10%: **73% vs 39%** (+34, CI [30,39])
- spot L1 move-side drain>10%: **72% vs 35%** (+38)
- OKX taker flow>0 (2s, BTC): **79% vs 48%**; >200 BTC: 34% vs 7%
- spot ti30>0 @-1s: 60% vs 51% (+9)
- perp/spot obi_l1>0 @-50ms: 53/47% vs 47/43% (weak)
- PF up-mid dev>0.5c: 29% vs 27% (null); PF flow>0: 45% vs 41% (null)
- PF obi_up>0 @-50ms: 55% vs 46% (+9, weakest real)
- books25 Up-token L1 drain>10%: 58% vs 48% (+10, weaker than BN books)
- Robust to pretrend split (cold-start n=511: perp drain 75%, OKX flow 81%).
- Big moves (≥$20, n=35): sidedrain 46% — news-like jumps arrive w/o book warning; okx flow still 77%.

## Takeaway
PF updown book shows ~nothing before a move (structural ~0.55s lag). Warnings live on
BN perp/spot books (L1 drain ~73-75%) + OKX/BN taker flow (~80%), visible 0.5-2s ahead.
Next: per-fill forensic for QB/Emos/1cff/3872/c564 losing fills (fills parquet + these streams).

## Reverse direction (application view) — 14 clean days 11/24-12/7, 100ms grid
Base rate (any bin -> move in next 2s): P(>=$8)=21.3%, P(>=$12)=11.4%, P(>=$20)=3.8%.
Simple signals have LOW absolute precision (lift ~1.3 in all-regime). Regime is everything:
- quiet regime (trailing 60s RV < day median): base12 drops to 1.5%, base20 to 0.20%.
- best combo d30f500ti (perp&spot drain>=30% + OKX|flow|>=500 + ti agree, quiet): 57 alerts/day,
  prec12 6.9% (4.6x lift), prec20 0.85% (4.2x), median in-dir move $1.7, t_half p50 ~0.6s.
- drain-only in volatile regime is ANTI-informative (9.6% < 11.4% base; fires in post-move churn).
- persistence (3 consecutive bins) HURTS (enters late).
Outputs: reverse_ladder.csv, reverse_signals.csv, reverse_alerts.npz.

## Signal mining (mine_signals.py, top_signals.py) — 14 days, 27 candidates
INVALID (data artifact): L2/L3 depth signals (l3ratio/l3drain/wallpull) — perp depth recorder stores
partial updates (unchanged levels=0); obi5==obi1 same reason. Do not use L2-L5 from this file.
NEW STARS (quiet regime, base12=1.5%/base20=0.20%):
- microprice ABS dev: micro>=$0.6-1.5 (=(ask*qb+bid*qa)/(qa+qb)-mid). 7-28 alerts/day,
  prec12 12-15% (8-10x), prec20 4.3-6.9% (20-34x), med mv $5+. Spread-relative w/o floor = noise.
- spread wide >=3x day-median (sprx3): 142/day, prec12 13.4% (8.9x), prec20 3.2% (15.7x),
  p12_min 5.5% -> EVERY day >=3.7x lift; works in ALL regimes too (31.4% vs 11.4%, worst day 22.6%).
  Makers pull quotes before jumps.
- obiflip (obi crosses +-0.2 in 2s): 3116/day, 3.6x lift — high-budget soft signal.
WEAK/DEAD: okx flow alone (1.4-1.9x), lead-lag spot/okx (1.9x), basis (1.2-1.5x),
PF-side flow/bigtrade (1.2-1.35x), cnt5s activity (anti). OR-combos dilute (noisy leg dominates).
Co-fire Jaccard: micro_1$ vs sprx2 ~= 0.00-0.05 (INDEPENDENT); drain<->flip J .16-.52 (redundant);
okx J~0 with all. Use TIERED actions per signal, not OR-blends.
Outputs: mine_all.csv, top_signals.csv, mine_alerts.npz.

## Enriched fills signals (fills_signals.py) — telonex fills cols: maker/taker/tx/li/is_file/amt/px/fee
Clock: fills ts = BSC block time (1s granularity); offset vs perp clock measured via xcorr w/ recorder flow.
diag: ~930k fills/day, 10.3k takers/day, 50% taker fills is_file, dir=(tside==buy)*(mirrored?-1:1).
7 feature families (flow/topshare/big/nonfile/burst/makerhit/informed-addr), train 6d -> test 6d split:
ALL FLAT. Informed-address signal = mirage: train lift20 4.4x -> test 0.47x. Address alpha does not persist.
Counterparty/concentration/order-type add nothing over aggregate PF flow (1.2-1.5x quiet, <=0.5 all-regime).
Conclusion: PF trade-stream signal content is thin; strong signals are CEX-book side (micro/spread/drain).
fills' real value = forensic counterparty analysis (who ran over whom), not prediction.

## Per-fill forensic (forensic.py) — 12 days, five makers' BTC5m maker fills
Addresses: QB=0x5e49..377e, Emos=0x7d32..7091, 1cff=0x1cff..336d, 3872=0x3872..9d1d, c564=0xc564..15fd.
Timing: per-slot chain->PM lag (corr>=0.5, p50 1s p90 10s BSC drift) +0.55s; definite pre-window [t-2s, t).
1cff ~0 fills, 3872 178 fills on-chain (transfer-driven accounts, known). QB 221k fills -$60k net 10s-mark.
KEY FINDING: QB big losers (<=-$10) -$301k/12d: only 15.4% jump-caused (perp>=$8 against in 2s).
Non-jump drift = 84.6%. Even jump-caused: warn coverage 39% (2s) / 54% (2s+5s). Non-jump coverage 24%/42%.
QB perp_fwd_against: p50=$0 for ALL fill classes; losers p75=$4.4. Bleeding = sub-jump adverse drift, thousands of fills.
=> jump-signal system cannot fix maker bleed; consistent w/ forward 73% / reverse 10-17% precision.
Actionable: (1) age guard (loss escalates 180-289s: -$120k of -$435k big-loss$), (2) hard-signal jump guard saves
~6% of QB big-loss $ (~$18k/12d) nearly free, (3) non-jump bleed needs inventory/width controls or 15m (known).

## Extra signals (extra_signals.py, anydir_signals.py) — 13 days 11/24-12/7 (11/23 file missing)
Hawkes = exp-kernel trade intensity (ewm approx), OKX trades BTC; per-day quantile thresholds; 50-bin suppression.
Each new signal also evaluated REVERSED (_rev = sign flipped). Outputs: extra_all.csv, extra_by_hour.csv, anydir_all.csv.

### Hawkes: real, second-tier, and direction ~random — the value is the BURST
- Quiet: hk_burst (tot λ τ=2s ≥q99.5) 56/day, prec12 5.4% (3.6x), prec20 1.72% (8.5x); hk_accel 132/day 3.3x/8.4x;
  hk_imb2 147/day 3.2x/7.8x; hk_imb10 61/day 3.0x/7.8x. All 14 days. Tier with obiflip/drain, below micro/sprx3.
- fwd ≈ rev (burst rev 8.7x lift20 ≈ fwd 8.5x) => imbalance sign adds ~nothing; burst predicts "big move", not direction.
- ONLY flow signal that survives ALL regimes: any_hkburst all-regime prec12 42% (3.5x) / prec20 27% (6.8x) vs
  drain30 all-regime 1.35x/1.39x (anti-trend churn). hk_pf5 (PF trades) dead 1.3x — PF stream thin, consistent.

### Any-direction precision (pull BOTH sides; measured max|move| in 2s, quiet regime)
- any_micro1: 14/day, prec12 17.8% (12.0x), prec20 5.7% (29.7x)
- any_sprx3: 142/day, 12.5% (8.4x), 2.9% (15.0x)
- any_hkburst: 56/day, 9.9% (6.7x), 2.4% (12.6x)   <- only flow-based any-dir signal, works in all regimes
- any_obiflip: 3116/day, 7.1% (4.8x), 1.1% (5.9x); any_drain30: 5113/day, 6.6% (4.4x), 1.1% (5.6x)
=> tiered maker-defense: micro1 (12-30x, rare) > sprx3 (8-15x) > hkburst (7-13x) > flip/drain (4-6x, high budget).

### OBI family: level signals weak AND not reverse; momentum/flip moderate
- s_obi30/50 (spot), k_obi30 (OKX), pf_obi30 (PF up): quiet lift12 1.3-1.9x, rev ≤1.05x => not fadeable, just weak.
- k_obiflip 2.1x, p_obimom (d(obi_l1)/2s) 3.1x quiet BUT p_obimom all-regime 0.88x (fires in churn) => quiet-only.
- k_ti30 (OKX book ti_30s) fwd dead (1.0x lift20), rev 2.8x lift20 (268/day) => mild contrarian flow exhaustion, weak.

### Time-of-day: NOT USABLE in this dataset (coverage artifact)
Perp feed has whole degraded/missing blocks by day (e.g. 11/25 has only hrs 0-12; 12/02 hrs 0-5 at 22-48% cov;
12/05 hrs 10-17 at 20-67% cov). keep-mask is perp-only, so per-hour tables mix different day subsets per hour;
quiet-base12 by hour (0.16%-2.9%, 18x range) reflects WHICH days are clean at that hour, not market structure.
Apparent 8-16x lifts at 14-16 UTC for OBI signals = tiny-base artifacts (stale-fill bins + few real alerts). Do not trade on it.
Session rollup only robust takeaway: sprx3 lift stable-to-better in every session (quiet 4.6-7.3x, US best).
k_ti30 "contrarian reverse" RETRACTED: per-day lift12 0.39-4.54 no consistency (12/05 spike carried the mean) = noise.

## Extra round 2 (extra2_signals.py) — queue-race report 3.5 inventory gaps + t-into-slot
Report cross-ref (pf_queue_race_report_20261207.html 3.5 信号总账): of its A/B/D signal inventory, the untested-in-premove
gaps were BN r1/5/10 (ridge taker features), perp-spot OBI diff z, obi5 depth (OKX recorder is 5-level-valid, BN perp is not),
gamma/t_rem conditioning. R3 cancel-imbalance proxy = L1 drain (already covered); BN trade flow = no feed; queue-depletion/
MY-skew = PF-queue specific, out of scope here.

### Momentum/reversal: 5-10s REVERSAL is a new star; 1s works both ways (move-in-progress)
- r5_rev (fade top-1% 5s perp move): 61/day, quiet prec12 11.9% (7.9x), prec20 5.1% (25.0x), lift12_min 3.07 all days.
- r10_rev: 39/day, prec12 14.4% (9.6x), prec20 6.8% (33.5x = best lift20 of the whole study) BUT lift12_min=0 (one dead day) =>
  r5_rev robust star, r10_rev high-mean fragile-tail. Continuation also real at 5-10s (6.1-6.6x/9.3-11.2x), reversal dominates.
- r1: BOTH cont (6.1x/11.5x, 298/day) and rev (4.6x/9.7x) work => 1s alert = "move in progress / about to extend",
  direction-agnostic value (price-side analog of hk_burst). Spot momentum weak (2-2.7x), no lead-lag increment over perp.
- Mechanism: sharp 5-10s move -> snap-back within 2s (liquidation/stop-run bounce). Co-fire with micro1/sprx3 NOT yet
  measured (likely overlaps post-move; check Jaccard before stacking).
### perp-spot OBI diff z (dobi_z): moderate, matches report verdict
660/day quiet 3.9x/4.7x; rev dead 0.83x. Not a star. k_obi5_30 == k_obi30 EXACTLY (same n/prec to 6 digits) =>
OKX obi_l5 carries no extra info beyond l1 in this recorder.
### T-into-slot (gamma proxy, bt%300 60s buckets): FLAT — no end-of-slot arming needed for the CEX-jump channel
Quiet base12 1.45-1.77% flat across all 5 buckets; any-tier lifts hold in every bucket (any_micro1 6.8-12.9x,
any_sprx3 5.2-7.5x, any_hkburst ~4x except noisy bucket2). Report's B0 last-60s sensitivity = PF-slot gamma dynamics,
NOT perp-jump clustering; does NOT refute PF settlement-pin risk at t->300 (different target).
Outputs: extra2_all.csv, extra2_by_tslot.csv.

## DATA-QUALITY RESOLUTION (stack_eval2 -> v3): the 8h "plateaus" were forward-fill, not dead feed
v2 gate (max identical-mid run on gl-sampled bins) skipped 12/13 days: gl() forward-fills LAST value across
coverage gaps, so dropped hours LOOK like frozen book. Correct metric: per-bin STALENESS = bt - ts(last perp row);
bins stale >3s -> NaN (excluded everywhere). After staleness filter: all days' live-book frozen runs <=189s
(1203 = mostly-silent feed, livefrac 0.42, real moves only in live pockets). No day needs dropping; livefrac
1127=0.87, 1203=0.42, 1204=0.60, 1205=0.61, 1207=0.83, others >=0.99. Earlier extra/anydir rounds used
forward-filled gaps -> bases slightly diluted on gap days; conclusions unchanged (only 1203 quiet collapse was
material, now explained). gl-fill without staleness filter is BANNED for future work on this recorder.
NB: 70% dup timestamps + 97% row-frozen is NORMAL for this recorder (dup book rows at same ts); only bin-level
staleness and live-bin frozen runs are meaningful quality metrics.

## Tiered stack (stack_eval3.py) — DEV=11/24-11/30 (7d), HOLDOUT=12/01-12/07 (7d), staleness-filtered
Tiers: T1 any_micro1 | T2 any_sprx3+any_r5+any_r10 | T3 any_hkburst | T4 any_obiflip+any_drain30.
Within-tier suppression 5s. incr = tier alerts with no higher-tier alert within +-10s (bin space).
Jaccard (quiet): r5-r10 0.23, obiflip-drain30 0.29, hkburst-r5 0.09, all else <=0.09 => r-family adds real coverage.
### Per-tier quiet, DEV vs HOLDOUT (lift12/lift20)
- T1: dev 8.7x/24.3x (11.6/d) -> holdout 11.7x/26.6x (18/d). GENERALIZES.
- T2: dev 5.8x/10.7x (147/d) -> holdout 8.3x/16.1x (178/d). GENERALIZES.
- T3 hkburst: total dev 11.2x/19.9x -> holdout 5.5x/20.9x; INCR dev 9.1x/9.4x (14/d), holdout 4.8x/15.6x (9/d).
  Real incremental burst alerts beyond T1+T2, modest volume. (v2's "T3 adds nothing" was an attribution bug:
  window was computed over alert ordinals, not bins.)
- T4: incr dev 5999/d 2.1x/1.8x, holdout 3694/d 3.4x/3.2x. High-budget recall blanket, small lift, dilutes prec.
### Combined dedup stream (quiet): recall(thr12) dev 43.7% / holdout 45.4%; recall(thr20) 46.2%/47.9%.
Precision: thr12 dev 3.1% -> holdout 8.3%; thr20 0.40% -> 1.30%. Per-day precision varies 0.4%-25% with day
regime (calm weekend dev days vs post-12/03-crash vol holdout days) — production must stay per-day quantile-adaptive
(current design already is). Stack structure generalizes; no tier dies OOS.
Outputs: stack3_tiers.csv, stack3_combined.csv.

## PnL counterfactual (pnl_stack2.py) — skip fills covered by pre-alert, QB/Emos real fills, 10s markout
Coverage: alerts_dump.py (stack_alerts_slim.npz, perp-clock bins) joined to maker_fills.pkl on t_perp.
Savings = -sum(loss_usd of skipped fills); opp cost included (skipped winners count negative). Upper bound: assumes
pull always succeeds, no replacement-fill modeling (queue-race real-queue model showed old fill-model optimism +17.9/d).
### Net effect is real but small; selective tiers ~zero, blanket ~$1.8k/day on QB's -$5.2~-8.2k/day bleed
- Skip T1 only (micro1): 53-80 skips/day, net +$41-46/day for QB (0.9% of bleed). big-loss coverage 4%.
- Skip T1-2: 698-772 skips/day, QB net +$223/day dev, **-$22/day holdout (~0, sign not stable per-day)**.
- Skip T1-4 (blanket): 26-39% of all fills skipped, QB net +$1,784-1,816/day DEV≈HOLDOUT (consistent!), bleed cut
  22-35%, still -$3.4~-6.5k/day. Gross saving $12-16k/day but opp cost $10-14k/day eats ~89% of it.
- C=10s T1-4 pnl_after ~0 = artifact of skipping 96.6% of volume (not trading), NOT success.
- Root cause: covered all-fills markout == uncovered (-0.008 vs -0.008 dev); adverse selection lives entirely in the
  5% tail (big_loss -0.27/share); alerts can't separate good from bad fills at per-fill granularity (base-rate problem).
  T1-2 covers only ~5% of big-loss fills because the stack targets the jump channel while 84.6% of QB bleed is
  non-jump sub-$12 drift (forensic). Consistent w/ queue-race final report: faster-escape defenses are marginal,
  adverse selection is structural.
- Possible remaining lever: SIDED skip (skip only signal-threatened side, keep other side) — halves opp cost by
  construction; but burst-signal direction is ~random (fwd=rev), only r5_rev/sprx3 carry direction. Untested.

## PF books25-native signals (pf25_*.py) — 2026-12-08, "用 PF 全量盘口找逆选防御"
Data: books25 全量 25 档 Up 簿 (81 天 20260805-20261201, ~12 upd/s, 196MB/d) -> pf25_features.py
抽 1s 特征 (staleness>3s NaN; 价类单位=分): mid/spr/microdev/obi1-5/near-depth/L1sz/1s差分/mom1/mom5/
thru(穿透计数)/flow(L1缩量代理)/age + 标签 maxup/dn 2s/5s fwd。**事故与修复**: 标签首次抽取 mid 已 ×100
为分, mom/label 又 ×100 -> 全线放大 100 倍 (base any2>=10c 假值 63%); Mac 重抽 81 天后修复
(08-05 实测 P>=10c=3.2%)。标签有效性=前向窗每秒 age<=3s (防 60s 沉默后一跳算进 2s); lift 按
(day x 30s secbin) cell 基率算 (吸收 slot 内 gamma 递增)。挖 18 天: DEV=12d 8-10 月, HOLDOUT=11 月 5d+12/01。
### PF 原生信号结果 (quiet, thr10-50c)
- **pf_sprx5 (PF 价差>=5x 日中位): 明星**。dev lift 2.5-3.7x, holdout 7.1x (thr10 any2), all-regime
  5.6x, 38-89/d, prec 38%。机制=其他 maker 跳前撤单 (与 CEX sprx3 同源但在 PF 簿上更强)。pf_sprx3:
  dev 2.2-2.8x, holdout 3.4-4.2x, 175/d。
- pf_mom1/mom5 (PF mid 动量=进行中): dev 2.1-3.5x, holdout 2.3-3.0x, 中等, 双向同效。
- 弱/不稳: depletion/dnear/thru (机制对, 1s 粒度 lift 仅 holdout 2-2.6x, dev 1-2x), flow~2-3x holdout,
  obi level dev/holdout 不一致, mom5_rev dev=0 holdout=9.4x = 12/01 行情产物 (fragile)。
### 共烧 (12/01, perp-clock, ±10s): T5 65% 被 CEX 覆盖, T6 60%; **方向一致率仅 40-54%**
(PF 簿信号是 any-dir 威胁而非方向预测); T5 未覆盖警报 prec10 仍 44% (n=18) -> 有独立信息。
### guard_sim2 (12/01, 288 slots, 修 ask 分支转写 bug 后基线 -$2,994/d)
base -2994 | CEX both -2434 (+560) | CEX sided -2626 (+369) | **PF sided -2806 (+189)** | PF both -2747 (+247)
| CEX+PF sided -2445 (+549 vs base, +180 vs CEX sided, +0 vs CEX both)。
逐笔分解 (base fills, mo=60s 公允价 markout): PF 覆盖 11.3% 成交但专挑坏成交 (mo -0.618 vs 未覆盖
-0.282/fill); CEX+PF 合计覆盖 54.2%, 未覆盖仍 -0.443/fill; 尾部 (mo<=-$1, 3,239 笔) 覆盖 50.7%。
### 结论
PF 订单簿变化有真实独立信号 (sprx5 最强), 但 1s 动作粒度+0.55s 盘口滞下: 单用 +$190-250/d (基线 6-8%),
叠 CEX 无增量 (CEX 更快看到同一事件); 剩余 ~46% 成交/49% 尾部逆选是结构性 sub-jump drift, jump 通道
信号解决不了 (与 forensic/pnl_stack 结论一致)。方向符号不可靠 -> PF 层更适合双边拉宽而非单边撤。
下一步杠杆 (正交于信号): age guard (180s+ 仓位恶化, forensic 已证), 宽度/库存控制, 100ms 动作粒度。
Outputs: ~/research_notes/pf25/ (feat npz 18d, pf25_mine.csv, pf25_summary.csv, stack_alerts_merged.npz,
guardsim2_fills_base.parquet); Mac: ~/trading/research/pf25/*.npz (81d), premove/guard_sim2_20261201.json。
