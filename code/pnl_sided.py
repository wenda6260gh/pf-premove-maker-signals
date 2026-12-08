"""Sided skip PnL: skip only fills whose side is threatened by the signed alert (sign*mdir < 0).
mdir>0 = maker profits when prob mid rises; alert sign +1 = predicts perp up (prob up)."""
import pandas as pd, numpy as np

M = pd.read_pickle(r"C:\Users\Wenda LOU\research_notes\premove_20261201\maker_fills.pkl")
Z = np.load(r"C:\Users\Wenda LOU\research_notes\premove_20261201\stack_alerts_signed.npz")
DEV = [f"2026{d}" for d in range(1124, 1131)]
TIERS = {2: [1,2], 4: [1,2,3,4]}
pd.set_option("display.width", 300)

# per fill: signed coverage per tier-set: latest alert sign in (t-C, t] per tier k -> take min tier present
def signed_cover(M, C):
    sg = np.zeros(len(M), dtype="int8")   # net sign of most recent alert among ALL tiers (any tier)
    tier_of = np.zeros(len(M), dtype="int8")
    for day in M.day.unique():
        m = M.day.values == day
        t0 = float(Z[f"{day}_t0"][0])
        tv = M.t_perp.values[m]
        best_t = np.zeros(len(tv), dtype="int8")
        best_s = np.zeros(len(tv), dtype="int8")
        for k in (1,2,3,4):
            ab = Z[f"{day}_t{k}_ab"]; sgn = Z[f"{day}_t{k}_sg"]
            at_t = t0 + ab.astype("float64")*0.1
            i1 = np.searchsorted(at_t, tv, side="right")-1
            ok = i1 >= 0
            hit = np.zeros(len(tv), dtype="int8")
            hs = np.zeros(len(tv), dtype="int8")
            if ok.any():
                vals = sgn[i1[ok]].astype("int8")
                good = at_t[i1[ok]] > tv[ok]-C
                hv = np.where(good, vals, 0).astype("int8")
                hit[ok] = (hv != 0).astype("int8")
                hs[ok] = hv
            upd = (hit==1) & ((best_t==0) | (k < best_t))
            best_t[upd] = k
            best_s[upd] = hs[upd]
        sg[m] = best_s
        tier_of[m] = best_t
    return sg, tier_of

for C in [2.0, 10.0]:
    sg, tk = signed_cover(M, C)
    M[f"sg{int(C)}"] = sg; M[f"tk{int(C)}"] = tk
M["split"] = np.where(M.day.isin(DEV), "dev", "holdout")

rows = []
for C in [2,10]:
    for who in ["QB","Emos"]:
        for sp in ["dev","holdout"]:
            d = M[(M.who==who)&(M.split==sp)].copy()
            nd = d.day.nunique()
            base = d.loss_usd.sum()/nd
            s = d[f"sg{C}"]; tk = d[f"tk{C}"]
            for lvl, tset in TIERS.items():
                cov = tk.isin(tset) & (s != 0)
                sided = cov & (s*d.mdir < 0)
                anti  = cov & (s*d.mdir > 0)
                for mode, sel in [("both", cov), ("sided", sided), ("anti", anti)]:
                    sav = -d.loss_usd[sel].sum()/nd
                    rows.append({"C":C,"who":who,"split":sp,"tiers":f"T1-{lvl}","mode":mode,
                        "skips/day":sel.sum()/nd, "net_sav/day":sav, "pnl_after/day":base+sav})
R = pd.DataFrame(rows)
for C in [2,10]:
    print(f"\n##### C={C}s #####")
    print(R[R.C==C].round(1).to_string(index=False))
