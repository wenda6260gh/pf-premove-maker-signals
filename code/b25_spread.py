"""Quick pass: books25 depth-drain stats + PF spread behavior around events."""
import pandas as pd, numpy as np, os, sys

THR_USD = 12.0
DAY = "20261201"; TAG = "btc5m"
OUT = os.path.expanduser("~/trading/research/premove")
ev = pd.read_pickle(f"{OUT}/events_{TAG}_{DAY}_thr{THR_USD:g}.pkl")
BINS = np.arange(-40, 21); OFF = {t: i for i, t in enumerate(BINS)}

def arr(r, c):
    v = r.get(c)
    if v is None or np.isscalar(v): return None
    a = np.array(v, dtype="float64")
    return a if a.ndim == 1 else None

rows = []
for _, r in ev.iterrows():
    dirn = r["dir"]
    f = {}
    for oc in ["up", "dn"]:
        a1 = arr(r, f"b25_{oc}_ask1sz"); b1 = arr(r, f"b25_{oc}_bid1sz")
        aL = arr(r, f"b25_{oc}_askL3"); bL = arr(r, f"b25_{oc}_bidL3")
        if a1 is not None and not np.isnan(a1[OFF[-40]]):
            side_a, side_b = (a1, b1) if dirn > 0 else (b1, a1)
            f[f"{oc}_L1_drain"] = (side_a[OFF[-40]] - side_a[OFF[-1]]) / max(side_a[OFF[-40]], 1e-9)
            if aL is not None and not np.isnan(aL[OFF[-40]]):
                side_aL = aL if dirn > 0 else bL
                f[f"{oc}_L3_drain"] = (side_aL[OFF[-40]] - side_aL[OFF[-1]]) / max(side_aL[OFF[-40]], 1e-9)
            f[f"{oc}_touch_sz_ratio"] = side_a[OFF[-40]] / max(side_b[OFF[-40]], 1e-9)
    ua = arr(r, "pf_upask"); ub = arr(r, "pf_upbid")
    if ua is not None:
        f["pf_spr_start"] = ua[OFF[-40]] - ub[OFF[-40]]
        f["pf_spr_end"] = ua[OFF[-1]] - ub[OFF[-1]]
    rows.append(f)
F = pd.DataFrame(rows)
F.insert(0, "dir", ev["dir"].values)
print("events with b25:", F.up_L1_drain.notna().sum(), "/", len(F))
for oc in ["up", "dn"]:
    for k in [f"{oc}_L1_drain", f"{oc}_L3_drain"]:
        v = F[k].dropna()
        if len(v): print(f"{k:>14s}: P(drain>10%)={(v>0.10).mean():.3f} P(drain>30%)={(v>0.30).mean():.3f} median={v.median():+.3f} n={len(v)}")
s0 = F.pf_spr_start.dropna(); s1 = F.pf_spr_end.dropna()
print(f"\nPF up-token spread: start(−2s) median={s0.median():.3f}  end(−0.05s) median={s1.median():.3f}  (n={len(s0)})")
