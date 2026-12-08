"""Actual settlement PnL per fill: pnl = mdir*(o - px)*amt. Compare with 10s markout; redo skip counterfactual on actual basis."""
import pandas as pd, numpy as np

M = pd.read_pickle(r"C:\Users\Wenda LOU\research_notes\premove_20261201\maker_fills.pkl")
O = pd.read_csv(r"C:\Users\Wenda LOU\research_notes\premove_20261201\slot_outcomes.csv")
Z = np.load(r"C:\Users\Wenda LOU\research_notes\premove_20261201\stack_alerts_slim.npz")
DEV = [f"2026{d}" for d in range(1124, 1131)]
pd.set_option("display.width", 300)

O = O[~O.stale]
O["day"] = O["day"].astype(str)
M["day"] = M["day"].astype(str)
M = M.merge(O[["day","st","o"]], on=["day","st"], how="left")
print("fills w/o outcome:", M.o.isna().mean().round(4))
M["pnl_settle"] = M.mdir*(M.o - M.px)*M.amt
M["split"] = np.where(M.day.isin(DEV), "dev", "holdout")

# coverage (reuse cover from before)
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

print("\n===== ACTUAL settlement PnL (10s markout in parens) =====")
G = M.groupby(["who","split"]).apply(lambda d: pd.Series({
    "days": d.day.nunique(),
    "fills": len(d),
    "settle_pnl": d.pnl_settle.sum(),
    "per_day": d.pnl_settle.sum()/d.day.nunique(),
    "mark10s_per_day": d.loss_usd.sum()/d.day.nunique(),
    "win_fill%": 100*(d.pnl_settle>0).mean(),
}) , include_groups=False).reset_index()
print(G.round(1).to_string(index=False))

print("\n===== QB per-day actual =====")
qb = M[M.who=="QB"]
g = qb.groupby("day").apply(lambda d: pd.Series({
    "split": d.split.iloc[0], "fills": len(d),
    "settle": d.pnl_settle.sum(), "mark10s": d.loss_usd.sum(),
    "sav_skipT14_C2_settle": -d.pnl_settle[d.cov2>0].sum(),
    "sav_skipT14_C2_mark": -d.loss_usd[d.cov2>0].sum(),
}), include_groups=False).reset_index()
g["settle_after_skip"] = g.settle + g.sav_skipT14_C2_settle
print(g.round(0).to_string(index=False))
print("\nQB totals: settle", g.settle.sum().round(0), " mark10s", g.mark10s.sum().round(0),
      " settle_after_skip", g.settle_after_skip.sum().round(0))

print("\n===== skip counterfactual on ACTUAL settle basis (all makers) =====")
for who in ["QB","Emos"]:
    for sp in ["dev","holdout"]:
        d = M[(M.who==who)&(M.split==sp)]
        nd = d.day.nunique()
        sk = d.cov2>0
        sav = -d.pnl_settle[sk].sum()/nd
        print(f"{who} {sp}: base {d.pnl_settle.sum()/nd:,.0f}/d | skip C=2: net {sav:,.0f}/d "
          f"(gross {-d.pnl_settle[sk&(d.pnl_settle<0)].sum()/nd:,.0f}, opp {d.pnl_settle[sk&(d.pnl_settle>0)].sum()/nd:,.0f}) "
          f"| after { (d.pnl_settle.sum()-d.pnl_settle[sk].sum())/nd:,.0f}/d | cov {100*sk.mean():.1f}%")

print("\n===== Emos per-day actual =====")
em = M[M.who=="Emos"]
g2 = em.groupby("day").apply(lambda d: pd.Series({
    "split": d.split.iloc[0], "fills": len(d),
    "settle": d.pnl_settle.sum(), "mark10s": d.loss_usd.sum(),
    "o_cov%": 100*(1-d.o.isna().mean()),
}), include_groups=False).reset_index()
print(g2.round(0).to_string(index=False))

print("\n===== markout -> settle divergence =====")
for who in ["QB","Emos"]:
    d = M[M.who==who]
    print(f"{who}: mark10s {d.loss_usd.sum()/d.day.nunique():,.0f}/d -> settle {d.pnl_settle.sum()/d.day.nunique():,.0f}/d "
          f"(recovery {(d.pnl_settle.sum()-d.loss_usd.sum())/d.day.nunique():,.0f}/d)")
