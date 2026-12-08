#!/usr/bin/env python3
"""pf_fill_cov.py — per-fill adverse-selection coverage decomposition (base fills vs alerts).

Loads guardsim2 fills (base config) + merged alerts; labels each fill by whether it fell
within a guard window of: CEX tiers (1-4), PF tiers (5-6), either. Markout = mo (60s fwd fair).
Output: coverage of adverse fills (mo<0) by channel; avg mo by covered/uncovered.
"""
import numpy as np, pandas as pd, os

DATA = os.path.expanduser("~/research_notes/pf25")
MAC = "mac-sg"  # fills fetched separately to ~/research_notes/pf25/
DAY = "20261201"
PM2PERP = 0.55


def main():
    fills = pd.read_parquet(os.path.expanduser(f"~/trading/research/premove/guardsim2_fills_base.parquet")) \
        if os.path.exists(os.path.expanduser("~/trading/research/premove/guardsim2_fills_base.parquet")) else None
    if fills is None:
        fills = pd.read_parquet(os.path.expanduser(f"~/research_notes/pf25/guardsim2_fills_base.parquet"))
    Z = np.load(f"{DATA}/stack_alerts_merged.npz")
    t0 = float(Z[f"{DAY}_t0"][0])
    # fill time: slot st (epoch sec) + k seconds -> perp-clock time ~ st + k (slots are PM clock; approx)
    # engine st is slot epoch (PM); guard events used PM2PERP shift; keep PM clock for both.
    # alert seconds in PM clock: pm_t = t0 + ab*0.1 + PM2PERP
    fills["pm_t"] = fills["st"].astype(np.float64) + fills["k"].astype(np.float64)

    def alert_times(tier):
        ab = Z[f"{DAY}_t{tier}_ab"]
        return t0 + ab.astype(np.float64) * 0.1 - PM2PERP, Z[f"{DAY}_t{tier}_sg"]

    cex_t = np.concatenate([alert_times(k)[0] for k in (1, 2, 3, 4)])
    pf_t = np.concatenate([alert_times(k)[0] for k in (5, 6)])
    cex_t.sort(); pf_t.sort()

    def cov(times, t, w=6.0):
        i = np.searchsorted(times, t)
        ok = False
        for j in (i - 1, i):
            if 0 <= j < len(times) and abs(times[j] - t) <= w:
                ok = True
        return ok

    samp = fills.sample(min(20000, len(fills)), random_state=0)
    c_cov = np.array([cov(cex_t, t) for t in samp["pm_t"]])
    p_cov = np.array([cov(pf_t, t) for t in samp["pm_t"]])
    mo = samp["mo"].to_numpy() * samp["sh"].to_numpy()  # usd markout 60s
    neg = mo < 0
    print(f"n={len(samp)} adverse(mo<0)={neg.mean()*100:.1f}%  total_mo=${mo.sum():.0f}")
    for nm, m in (("CEX(1-4)", c_cov), ("PF(5-6)", p_cov), ("either", c_cov | p_cov)):
        print(f"{nm}: cover all fills {m.mean()*100:.1f}% | cover adverse {m[neg].mean()*100:.1f}% | "
              f"mo|cov=${mo[m].sum():.0f} ({mo[m].sum()/max(m.sum(),1):.3f}/fill) "
              f"mo|uncov=${mo[~m].sum():.0f} ({mo[~m].sum()/max((~m).sum(),1):.3f}/fill)")
    # adverse tail coverage: mo < -$1
    tail = mo <= -1.0
    print(f"tail(mo<=-$1): n={tail.sum()}")
    for nm, m in (("CEX", c_cov), ("PF", p_cov), ("either", c_cov | p_cov)):
        print(f"  {nm}: cover tail {m[tail].mean()*100:.1f}%")


if __name__ == "__main__":
    main()
