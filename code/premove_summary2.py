"""Summarize pre-move events v2: hit rates vs baseline, lead-lag (peak-normalized), flows."""
import pandas as pd, numpy as np, os, sys, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SPOT_SHIFT_MS = float(sys.argv[1]) if len(sys.argv) > 1 else 50.0
PF_SHIFT_MS   = float(sys.argv[2]) if len(sys.argv) > 2 else 550.0
THR_USD       = float(sys.argv[3]) if len(sys.argv) > 3 else 12.0
DAY = "20261201"; TAG = "btc5m"
RAW = os.path.expanduser("~/trading/data/raw")
T0D = 1796083200.0
TA, TB = T0D + 3*3600, T0D + 10*3600
BINW = 0.05
OUT = os.path.expanduser("~/trading/research/premove")
ev = pd.read_pickle(f"{OUT}/events_{TAG}_{DAY}_thr{THR_USD:g}.pkl")
print("events:", len(ev), " with PF:", ev.pf_pbase.notna().sum())

BINS = np.arange(-40, 21)
OFF = {t: i for i, t in enumerate(BINS)}
PTS = [-40, -20, -10, -4, -1]

def arr(r, c):
    v = r.get(c)
    if v is None or np.isscalar(v):
        return None
    a = np.array(v, dtype="float64")
    return a if a.ndim == 1 else None

# ---------- event scalar features ----------
rows = []
for _, r in ev.iterrows():
    f = {}
    dirn = r["dir"]
    for nm in ["perp", "spot"]:
        obi = arr(r, f"{nm}_obi"); bq = arr(r, f"{nm}_bid1q"); aq = arr(r, f"{nm}_ask1q")
        ti = arr(r, f"{nm}_ti30")
        for t in PTS:
            f[f"{nm}_obi@{t}"] = obi[OFF[t]] if obi is not None else np.nan
            if ti is not None: f[f"{nm}_ti@{t}"] = ti[OFF[t]]
        sq = aq if dirn > 0 else bq
        if sq is not None and not np.isnan(sq[OFF[-40]]) and sq[OFF[-40]] > 0:
            f[f"{nm}_sidedrain"] = (sq[OFF[-40]] - sq[OFF[-1]]) / sq[OFF[-40]]
        if obi is not None:
            f[f"{nm}_obiflip"] = obi[OFF[-10]] - obi[OFF[-40]]
    pmid = arr(r, "pf_pmid")
    if pmid is not None:
        f["pf_pdev"] = (pmid[OFF[-1]] - pmid[OFF[-40]]) * dirn
        f["pf_obiup_last"] = arr(r, "pf_obiup")[OFF[-1]]
        uas = arr(r, "pf_upasksz"); ubs = arr(r, "pf_upbidsz")
        if uas is not None and not np.isnan(uas[OFF[-40]]) and uas[OFF[-40]] > 0:
            f["pf_askdrain"] = (uas[OFF[-40]] - uas[OFF[-1]]) / uas[OFF[-40]] * (1 if dirn > 0 else -1)
        flow = arr(r, "pf_flow")
        if flow is not None:
            f["pf_flow_pre"] = (flow[OFF[-1]] - flow[OFF[-40]]) * dirn
    for oc in ["up", "dn"]:
        a1 = arr(r, f"b25_{oc}_ask1sz"); b1 = arr(r, f"b25_{oc}_bid1sz")
        if a1 is not None and not np.isnan(a1[OFF[-40]]):
            f[f"b25_{oc}_askdrain"] = (a1[OFF[-40]] - a1[OFF[-1]]) / max(a1[OFF[-40]], 1e-9) * (1 if dirn > 0 else -1)
            f[f"b25_{oc}_bidgrow"] = (b1[OFF[-1]] - b1[OFF[-40]]) / max(b1[OFF[-40]], 1e-9) * (1 if dirn > 0 else -1)
    rows.append(f)
F = pd.DataFrame(rows)
for c, v in [("dir", ev["dir"]), ("hour", ev["hour"]), ("size_1s", ev["size_1s"]), ("t_move", ev["t_move"])]:
    F.insert(0, c, v.values)
F.to_csv(f"{OUT}/feat_{TAG}_{DAY}_thr{THR_USD:g}.csv", index=False)
print("feature table:", F.shape)

# ---------- load streams for baseline + OKX trades ----------
print("loading ...", flush=True)
perp = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_perp_{DAY}.parquet", columns=["ts","mid","obi_l1","bid1_qty","ask1_qty"])
perp = perp[(perp.ts>=TA)&(perp.ts<TB)]
spot = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_spot_{DAY}.parquet", columns=["ts","mid","obi_l1","ti_30s","bid1_qty","ask1_qty"])
spot = spot[(spot.ts>=TA)&(spot.ts<TB)]; spot["ts"] = spot.ts + SPOT_SHIFT_MS/1000.0
okx = pd.read_parquet(f"{RAW}/perp/OKX_BTC-USDT-SWAP_trades_{DAY}.parquet", columns=["ts","sz","side"])
okx = okx[(okx.ts>=TA)&(okx.ts<TB)]
okx_sgn = np.where(okx.side=="buy", 1.0, -1.0); okx_t = okx.ts.values; okx_cs = np.concatenate([[0.0], np.cumsum(okx.sz.to_numpy()*okx_sgn)])
del okx
pf = pd.read_parquet(f"{RAW}/updown/{TAG}_obi_{DAY}.parquet", columns=["ts","slug","up_bid","up_ask","obi_up_l1"])
pf = pf[(pf.up_bid>0)&(pf.up_ask>0)]; pf["ts"] = pf.ts + PF_SHIFT_MS/1000.0
pf = pf[(pf.ts>=TA)&(pf.ts<TB)]
pf_g = {}
for sl, g in pf.groupby("slug"):
    g = g.sort_values("ts"); pf_g[sl] = (g.ts.to_numpy(), ((g.up_bid+g.up_ask)/2).to_numpy(), g.obi_up_l1.to_numpy())
del pf
pft = pd.read_parquet(f"{RAW}/updown/{TAG}_trades_{DAY}.parquet", columns=["ts","slug","token","size","side"])
pft["ts"] = pft.ts + PF_SHIFT_MS/1000.0
pft = pft[(pft.ts>=TA)&(pft.ts<TB)]
pft_g = {}
for sl, g in pft.groupby("slug"):
    g = g.sort_values("ts")
    sgn = np.where(g.side=="BUY",1.0,-1.0)*np.where(g.token=="up",1.0,-1.0)
    pft_g[sl] = (g.ts.to_numpy(), np.cumsum((g["size"].to_numpy()*sgn)))
del pft
print("loaded", flush=True)

def path_on_bins(t, v, bins):
    idx = np.searchsorted(t, bins*BINW, side="right") - 1
    out = np.full(len(bins), np.nan); m = idx>=0
    out[m] = v[idx[m]]; return out

rng = np.random.default_rng(7)
evset = ev.t_move.values
n_target = len(ev)*2
base_rows = []
while len(base_rows) < n_target:
    tb = rng.uniform(TA+60, TB-60)
    if np.min(np.abs(evset - tb)) < 30: continue
    dirn = 1 if rng.random() < 0.5 else -1
    bins = BINS + int(round(tb/BINW))
    f = {"dir": dirn}
    for nm, dfc in [("perp", perp), ("spot", spot)]:
        t = dfc.ts.values
        obi = path_on_bins(t, dfc.obi_l1.values, bins)
        bq = path_on_bins(t, dfc.bid1_qty.values, bins); aq = path_on_bins(t, dfc.ask1_qty.values, bins)
        for tt in PTS: f[f"{nm}_obi@{tt}"] = obi[OFF[tt]]
        sq = aq if dirn>0 else bq
        if not np.isnan(sq[OFF[-40]]) and sq[OFF[-40]]>0:
            f[f"{nm}_sidedrain"] = (sq[OFF[-40]]-sq[OFF[-1]])/sq[OFF[-40]]
        f[f"{nm}_obiflip"] = obi[OFF[-10]]-obi[OFF[-40]]
        if "ti_30s" in dfc:
            ti = path_on_bins(t, dfc.ti_30s.values, bins)
            for tt in PTS: f[f"{nm}_ti@{tt}"] = ti[OFF[tt]]
    # okx flow pre-window
    pos = np.searchsorted(okx_t, (tb-2.0, tb-0.05), side="right")
    f["okx_flow"] = (okx_cs[pos[1]] - okx_cs[pos[0]]) * dirn
    sl = int(np.floor(tb/300)*300); age = tb - sl
    if 10 <= age <= 295:
        key = f"btc-updown-5m-{sl}"
        if key in pf_g:
            A = pf_g[key]
            pmid = path_on_bins(A[0], A[1], bins)
            f["pf_pdev"] = (pmid[OFF[-1]]-pmid[OFF[-40]])*dirn
            f["pf_obiup_last"] = path_on_bins(A[0], A[2], bins)[OFF[-1]]
        if key in pft_g:
            tt, cs = pft_g[key]
            pos = np.searchsorted(tt, (tb-2.0, tb-0.05), side="right")
            f["pf_flow_pre"] = (cs[pos[1]]-cs[pos[0]])*dirn
    base_rows.append(f)
B = pd.DataFrame(base_rows)
print("baseline:", B.shape)

# OKX flow for events
okx_flow_ev = []
for _, r in ev.iterrows():
    tb = r.t_move; dirn = r["dir"]
    pos = np.searchsorted(okx_t, (tb-2.0, tb-0.05), side="right")
    okx_flow_ev.append((okx_cs[pos[1]] - okx_cs[pos[0]]) * dirn)
F["okx_flow"] = okx_flow_ev

# ---------- hit rates ----------
report = []
def add(name, ev_vals, ba_vals, min_n=30):
    e = pd.Series(ev_vals).dropna(); b = pd.Series(ba_vals).dropna()
    if len(e) < min_n or len(b) < min_n: return
    he = float((e>0).mean()); hb = float((b>0).mean())
    d = []
    for _ in range(2000):
        es = e.sample(len(e), replace=True); bs = b.sample(len(b), replace=True)
        d.append((es>0).mean() - (bs>0).mean())
    lo, hi = np.percentile(d, [2.5, 97.5])
    report.append({"feat": name, "hit_event": round(he,3), "hit_base": round(hb,3),
                   "diff": round(he-hb,3), "ci95": [round(float(lo),3), round(float(hi),3)], "n": int(len(e))})

for nm in ["perp","spot"]:
    for t in PTS:
        add(f"{nm}_obi>0 @{t}", F[f"{nm}_obi@{t}"], B[f"{nm}_obi@{t}"])
    if f"{nm}_ti@-20" in B:
        for t in [-20,-10,-1]:
            add(f"{nm}_ti>0 @{t}", F[f"{nm}_ti@{t}"], B[f"{nm}_ti@{t}"])
    add(f"{nm}_sidedrain>10%", F[f"{nm}_sidedrain"]-0.10, B[f"{nm}_sidedrain"]-0.10)
add("okx_flow>0 (2s, BTC)", F["okx_flow"], B["okx_flow"])
add("okx_flow>200 (2s)", F["okx_flow"]-200, B["okx_flow"]-200)
add("okx_flow>1000 (2s)", F["okx_flow"]-1000, B["okx_flow"]-1000)
add("pf_flow>0 (2s, sh)", F["pf_flow_pre"], B.get("pf_flow_pre"))
add("pf_flow>50 (2s)", F["pf_flow_pre"]-50, B.get("pf_flow_pre")-50 if B.get("pf_flow_pre") is not None else None)
add("pf_pdev>0.005", F["pf_pdev"]-0.005, B["pf_pdev"]-0.005)
add("pf_pdev>0.01", F["pf_pdev"]-0.01, B["pf_pdev"]-0.01)
add("pf_obiup>0", F["pf_obiup_last"], B["pf_obiup_last"])
if "pf_askdrain" in F:
    add("pf_askdrain>10%", F["pf_askdrain"]-0.10, B.get("pf_askdrain"))
for oc in ["up","dn"]:
    if f"b25_{oc}_askdrain" in F:
        add(f"b25_{oc}_askdrain>10%", F[f"b25_{oc}_askdrain"]-0.10, None or pd.Series(dtype=float))
R = pd.DataFrame(report)
print(R.to_string(index=False))
R.to_csv(f"{OUT}/hitrates_{TAG}_{DAY}_thr{THR_USD:g}.csv", index=False)

# ---------- lead-lag (peak-normalized) ----------
def first_cross(dev, peak_lo=OFF[-10], peak_hi=OFF[20], frac=0.3):
    seg = dev[peak_lo:peak_hi+1]
    seg = seg[~np.isnan(seg)]
    if len(seg) < 5: return np.nan
    thr = frac * np.nanmax(np.abs(seg))
    if thr <= 0: return np.nan
    for i in range(OFF[-40], peak_hi+1):
        if not np.isnan(dev[i]) and abs(dev[i]) >= thr:
            return BINS[i]
    return np.nan

lags = {"perp": [], "spot": [], "okx": [], "pf": []}
for _, r in ev.iterrows():
    for nm in ["perp","spot"]:
        md = arr(r, f"{nm}_middev")
        lags[nm].append(first_cross(md) if md is not None else np.nan)
    ko = arr(r, "okx_middev")
    lags["okx"].append(first_cross(ko) if ko is not None else np.nan)
    pm = arr(r, "pf_pmid")
    if pm is not None:
        base = pm[OFF[-40]]
        devp = (pm - base)*r["dir"]
        lags["pf"].append(first_cross(devp) if not np.isnan(pm).all() else np.nan)
    else:
        lags["pf"].append(np.nan)
LL = {k: pd.Series(v).dropna() for k, v in lags.items()}
print("\nlead-lag to 30% of |peak dev| in [-0.5s,+1s] (s, rel to perp t0):")
for k, s in LL.items():
    print(f"  {k:5s} n={len(s):4d} p10={s.quantile(.1):+.2f} p50={s.quantile(.5):+.2f} p90={s.quantile(.9):+.2f}")

# ---------- median paths ----------
def med_path(col):
    M = np.vstack([arr(r, col) for _, r in ev.iterrows() if arr(r, col) is not None])
    return np.nanmedian(M, axis=0)
ts_bins = BINS*BINW
fig, axes = plt.subplots(2, 3, figsize=(18, 9))
for j, col in enumerate(["perp_middev","spot_middev","okx_middev","perp_obi","spot_obi","pf_obiup"]):
    ax = axes[j//3][j%3]
    m = med_path(col)
    ax.plot(ts_bins, m, lw=1.5); ax.axvline(0, color="r", ls="--", lw=0.8)
    ax.set_title(col); ax.grid(alpha=0.3); ax.set_xlabel("s rel. t0")
fig.suptitle(f"median paths, perp jumps >= ${THR_USD:g}/1s ({DAY} {3}-{10}UTC n={len(ev)})")
fig.tight_layout(); fig.savefig(f"{OUT}/paths_{TAG}_{DAY}_thr{THR_USD:g}.png", dpi=110)
m = med_path("pf_pmid")
fig2, ax = plt.subplots(figsize=(8,4))
ax.plot(ts_bins, m, lw=1.5); ax.axvline(0, color="r", ls="--", lw=0.8)
ax.set_title("PF up-token mid median path"); ax.grid(alpha=0.3); ax.set_xlabel("s")
fig2.tight_layout(); fig2.savefig(f"{OUT}/pfpath_{TAG}_{DAY}_thr{THR_USD:g}.png", dpi=110)
print("\nsaved outputs to", OUT)
