"""Corrected ETA plot: each stream normalized by its OWN base at t0-1s, aligned dir."""
import pandas as pd, numpy as np, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.expanduser("~/trading/research/premove")
ev = pd.read_pickle(f"{OUT}/events_btc5m_20261201_thr12.pkl")
BINS = np.arange(-40, 21); OFF = {t: i for i, t in enumerate(BINS)}
tsb = BINS*0.05

def arr(r, c):
    v = r.get(c)
    if v is None or np.isscalar(v): return None
    a = np.array(v, dtype="float64")
    return a if a.ndim == 1 else None

def eta_ownbase(col):
    M = []
    for _, r in ev.iterrows():
        d = arr(r, col)
        if d is None: continue
        b = d[OFF[-20]]  # own base at -1s
        if np.isnan(b): continue
        M.append((d - b) / r["size_1s"])   # middev already dir-aligned in study script
    return np.nanmean(np.vstack(M), axis=0)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for col, lb in [("perp_middev","BN perp"), ("spot_middev","BN spot"), ("okx_middev","OKX swap")]:
    axes[0].plot(tsb, eta_ownbase(col), label=lb, lw=1.4)
axes[0].axvline(0, color="r", ls="--", lw=0.8); axes[0].legend(); axes[0].grid(alpha=.3)
axes[0].set_title("(X(t) - X(t0-1s)) * dir / perp move size")
axes[0].set_xlabel("s rel. t0 (perp clock)"); axes[0].set_ylim(-0.6, 1.4)

m = []
for _, r in ev.iterrows():
    d = arr(r, "pf_pmid")
    if d is None: continue
    b = d[OFF[-20]]
    if np.isnan(b): continue
    m.append((d - b) * r["dir"] * 100)
axes[1].plot(tsb, np.nanmean(np.vstack(m), axis=0), lw=1.4, color="green")
axes[1].axvline(0, color="r", ls="--", lw=0.8); axes[1].grid(alpha=.3)
axes[1].set_title("PF up-mid dev (cents, own base)"); axes[1].set_xlabel("s rel. t0")
fig.suptitle(f"event-triggered averages, perp jumps >= $12/1s, n={len(ev)} (12/1 03-10UTC)")
fig.tight_layout(); fig.savefig(f"{OUT}/eta_fixed.png", dpi=110)
print("saved eta_fixed.png")
