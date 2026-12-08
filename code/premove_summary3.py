"""v3: lead-lag via pooled xcorr of normalized paths; pretrend stratification; size/updown splits."""
import pandas as pd, numpy as np, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THR_USD = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
DAY = "20261201"; TAG = "btc5m"
OUT = os.path.expanduser("~/trading/research/premove")
ev = pd.read_pickle(f"{OUT}/events_{TAG}_{DAY}_thr{THR_USD:g}.pkl")
BINS = np.arange(-40, 21); OFF = {t: i for i, t in enumerate(BINS)}

def arr(r, c):
    v = r.get(c)
    if v is None or np.isscalar(v): return None
    a = np.array(v, dtype="float64")
    return a if a.ndim == 1 else None

# ---------- 1) lead-lag: pooled xcorr of size-normalized deviations ----------
def norm_dev(col):
    M, S = [], []
    for _, r in ev.iterrows():
        d = arr(r, col)
        if d is None: continue
        s = r["size_1s"]
        if not np.isnan(s) and s > 0:
            M.append(d / s); S.append(r["dir"])
    return np.vstack(M)

P = norm_dev("perp_middev")
lag_ms = np.arange(-1000, 1001, 50)
print("pooled xcorr lead-lag (ms): stream dev[k+lag] vs perp dev[k], k in [-40..20] bins")
for col in ["spot_middev", "okx_middev"]:
    S = norm_dev(col)
    n = min(len(P), len(S))
    Pn, Sn = P[:n], S[:n]
    corrs = []
    for L in lag_ms:
        sh = int(L/50)
        xs, ys = [], []
        for k in range(0, Pn.shape[1]):
            j = k + sh
            if 0 <= j < Sn.shape[1]:
                xs.append(Pn[:, k]); ys.append(Sn[:, j])
        x = np.concatenate(xs); y = np.concatenate(ys)
        m = ~(np.isnan(x) | np.isnan(y))
        if m.sum() < 1000: corrs.append(np.nan); continue
        x, y = x[m], y[m]
        corrs.append(float(np.mean((x-x.mean())*(y-y.mean()))/(x.std()*y.std())))
    corrs = np.array(corrs)
    imax = np.nanargmax(corrs)
    print(f"  {col:12s} best lag {lag_ms[imax]:+5d}ms corr={corrs[imax]:.3f}  (0lag={corrs[np.where(lag_ms==0)[0][0]]:.3f})")

# PF prob dev normalized by prob scale: use per-event pf pdev sign consistency instead
P_idx = []
M = []
for i, (_, r) in enumerate(ev.iterrows()):
    pm = arr(r, "pf_pmid")
    if pm is None: continue
    P_idx.append(i)
    base = pm[OFF[-40]]
    d = (pm - base) * r["dir"]
    M.append(d)
if M:
    PFm = np.vstack(M)
    Pc = P[P_idx]
    corrs = []
    for L in lag_ms:
        sh = int(L/50)
        xs, ys = [], []
        for k in range(0, Pc.shape[1]):
            j = k + sh
            if 0 <= j < PFm.shape[1]:
                xs.append(Pc[:, k]); ys.append(PFm[:, j])
        x = np.concatenate(xs); y = np.concatenate(ys)
        m = ~(np.isnan(x) | np.isnan(y))
        x, y = x[m], y[m]
        if m.sum() < 1000: corrs.append(np.nan); continue
        corrs.append(float(np.mean((x-x.mean())*(y-y.mean()))/(x.std()*y.std())))
    corrs = np.array(corrs)
    imax = np.nanargmax(corrs)
    print(f"  pf_pmid      best lag {lag_ms[imax]:+5d}ms corr={corrs[imax]:.3f}  (0lag={corrs[np.where(lag_ms==0)[0][0]]:.3f})")

# ---------- 2) pretrend stratification ----------
# recompute okx_flow (not in v2 CSV) from events + OKX trades
RAW = os.path.expanduser("~/trading/data/raw")
T0D = 1796083200.0
TA, TB = T0D + 3*3600, T0D + 10*3600
okx = pd.read_parquet(f"{RAW}/perp/OKX_BTC-USDT-SWAP_trades_{DAY}.parquet", columns=["ts","sz","side"])
okx = okx[(okx.ts>=TA)&(okx.ts<TB)]
okx_sgn = np.where(okx.side=="buy", 1.0, -1.0); okx_t = okx.ts.values
okx_cs = np.concatenate([[0.0], np.cumsum(okx.sz.to_numpy()*okx_sgn)])
del okx
okx_flow_ev = []
for _, r in ev.iterrows():
    tb = r.t_move; dirn = r["dir"]
    pos = np.searchsorted(okx_t, (tb-2.0, tb-0.05), side="right")
    okx_flow_ev.append((okx_cs[pos[1]] - okx_cs[pos[0]]) * dirn)

F = pd.read_csv(f"{OUT}/feat_{TAG}_{DAY}_thr{THR_USD:g}.csv")
F["okx_flow"] = okx_flow_ev
pretrend = []
for _, r in ev.iterrows():
    d = arr(r, "perp_middev")
    pretrend.append(abs(d[OFF[-40]]) / r["size_1s"] if d is not None else np.nan)
F["pretrend_frac"] = pretrend
cold = F[F.pretrend_frac < 0.3]
warm = F[F.pretrend_frac >= 0.3]
print(f"\npretrend stratification: cold (no drift 1s before base) n={len(cold)}, warm n={len(warm)}")
keys = [("perp_sidedrain", 0.10), ("spot_sidedrain", 0.10), ("spot_ti@-20", 0.0),
        ("okx_flow", 0.0), ("pf_obiup_last", 0.0), ("pf_pdev", 0.005)]
for k, thr in keys:
    for nm, sub in [("cold", cold), ("warm", warm)]:
        v = sub[k].dropna()
        if len(v) < 30: continue
        print(f"  {k:>18s}>{thr:<5g} {nm:4s}: hit={(v>thr).mean():.3f} n={len(v)}")
F.to_csv(f"{OUT}/feat_{TAG}_{DAY}_thr{THR_USD:g}.csv", index=False)

# ---------- 3) size & direction splits ----------
print("\nsize split: >=$20 vs <$20")
for nm, sub in [("big", F[F.size_1s>=20]), ("small", F[F.size_1s<20])]:
    for k, thr in [("perp_sidedrain",0.10), ("spot_ti@-20",0.0), ("okx_flow",0.0)]:
        v = sub[k].dropna()
        if len(v): print(f"  {k:>16s}>{thr:<5g} {nm:5s}: {(v>thr).mean():.3f} n={len(v)}")
print("\ndirection split:")
for nm, sub in [("up", F[F.dir>0]), ("down", F[F.dir<0])]:
    for k, thr in [("perp_sidedrain",0.10), ("okx_flow",0.0)]:
        v = sub[k].dropna()
        if len(v): print(f"  {k:>16s}>{thr:<5g} {nm:5s}: {(v>thr).mean():.3f} n={len(v)}")

# ---------- 4) ETA plot normalized ----------
def eta(col, scale=True):
    M = []
    for _, r in ev.iterrows():
        d = arr(r, col)
        if d is None: continue
        M.append((d * r["dir"]) / (r["size_1s"] if scale else 1.0))
    return np.nanmean(np.vstack(M), axis=0)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
tsb = BINS*0.05
for col, lb in [("perp_middev","BN perp"), ("spot_middev","BN spot"), ("okx_middev","OKX swap")]:
    axes[0].plot(tsb, eta(col), label=lb, lw=1.4)
axes[0].axvline(0, color="r", ls="--", lw=0.8); axes[0].legend(); axes[0].grid(alpha=.3)
axes[0].set_title("mid deviation / perp move size (aligned dir)")
axes[0].set_xlabel("s rel. t0 (perp clock)")
m = []
for _, r in ev.iterrows():
    d = arr(r, "pf_pmid")
    if d is None: continue
    m.append((d - d[OFF[-40]]) * r["dir"] * 100)
axes[1].plot(tsb, np.nanmean(np.vstack(m), axis=0), lw=1.4, color="green")
axes[1].axvline(0, color="r", ls="--", lw=0.8); axes[1].grid(alpha=.3)
axes[1].set_title("PF up-mid deviation (cents, aligned)"); axes[1].set_xlabel("s rel. t0")
fig.suptitle(f"event-triggered averages, perp jumps >= ${THR_USD:g}/1s, n={len(ev)}")
fig.tight_layout(); fig.savefig(f"{OUT}/eta_{TAG}_{DAY}_thr{THR_USD:g}.png", dpi=110)
print("\nsaved eta png")
