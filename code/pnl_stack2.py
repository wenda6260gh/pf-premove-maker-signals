"""PnL counterfactual v2: savings by coverage tier-set. QB fills, stack alerts.
skip set = fills with pre-alert tier in given set within cooldown C."""
import pandas as pd, numpy as np

M = pd.read_pickle(r"C:\Users\Wenda LOU\research_notes\premove_20261201\maker_fills.pkl")
Z = np.load(r"C:\Users\Wenda LOU\research_notes\premove_20261201\stack_alerts_slim.npz")
DEV = [f"2026{d}" for d in range(1124, 1131)]
pd.set_option("display.width", 260)

def cover(M, C):
    tier = np.zeros(len(M), dtype="int8")
    for day in M.day.unique():
        m = M.day.values == day
        t0 = float(Z[f"{day}_t0"][0])
        at_t = t0 + Z[f"{day}_ab"].astype("float64")*0.1
        at = Z[f"{day}_at"]
        tv = M.t_perp.values[m]
        i1 = np.searchsorted(at_t, tv, side="right")-1
        ok = i1 >= 0
        hit = np.zeros(len(tv), dtype="int8")
        if ok.any():
            vals = at[i1[ok]].astype("int8")
            vals[at_t[i1[ok]] <= tv[ok]-C] = 0
            hit[ok] = vals
        tier[m] = hit
    return tier

M["cov2"] = cover(M, 2.0)
M["cov10"] = cover(M, 10.0)
M["split"] = np.where(M.day.isin(DEV), "dev", "holdout")
M["big_loss"] = M.loss_usd <= -10
M["jump"] = M.perp_fwd_against >= 8

SETS = {1: {1}, 2: {1,2}, 3: {1,2,3}, 4: {1,2,3,4}}
def tiercol(c):  # highest included tier level = skip aggressiveness
    return c

rows = []
for C in [2.0, 10.0]:
    col = f"cov{int(C)}"
    for who in ["QB","Emos"]:
        for sp in ["dev","holdout"]:
            d = M[(M.who==who)&(M.split==sp)]
            ndays = d.day.nunique()
            base_pnl = d.loss_usd.sum()/ndays
            for lvl in [1,2,3,4]:
                sk = d[col].isin(SETS[lvl])
                sav = -d.loss_usd[sk].sum()/ndays
                gross = -d.loss_usd[sk & (d.loss_usd<0)].sum()/ndays
                opp = d.loss_usd[sk & (d.loss_usd>0)].sum()/ndays
                rows.append({"C":int(C),"who":who,"split":sp,"skip_tiers":f"T1-{lvl}",
                    "skip_fills_day":sk.sum()/ndays,"base_pnl/day":base_pnl,
                    "net_sav/day":sav,"gross_sav/day":gross,"opp_cost/day":opp,
                    "pnl_after/day":base_pnl+sav,
                    "bigloss_cov%":100*d.big_loss[sk].mean() if sk.sum() else np.nan})
R = pd.DataFrame(rows)
for C in [2,10]:
    print(f"\n##### C={C}s #####")
    print(R[R.C==C].round(1).to_string(index=False))

print("\n##### QB per-day, skip T1-2, C=2 and C=10 #####")
qb = M[M.who=="QB"].copy()
for C in [2,10]:
    sk = qb[f"cov{C}"].isin({1,2})
    qb[f"sk{C}"] = sk
g = qb.groupby("day").apply(lambda d: pd.Series({
    "split": d.split.iloc[0],
    "fills": len(d), "pnl": d.loss_usd.sum(),
    "sav_T12_C2": -d.loss_usd[d.sk2].sum(),
    "sav_T12_C10": -d.loss_usd[d.sk10].sum()}), include_groups=False).reset_index()
print(g.round(0).to_string(index=False))
print("\nQB skip T1-2 C=2:  total sav", g.sav_T12_C2.sum().round(0), " pnl_after", (g.pnl+g.sav_T12_C2).sum().round(0))
print("QB skip T1-2 C=10: total sav", g.sav_T12_C10.sum().round(0), " pnl_after", (g.pnl+g.sav_T12_C10).sum().round(0))
