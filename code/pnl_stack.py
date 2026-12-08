"""PnL counterfactual: skip QB/all-maker fills covered by stack alerts (cooldown C before fill).
Savings = -sum(loss_usd of covered fills); already net of opportunity cost (positive-markout covered fills count negative).
Dev=1124-1130, Holdout=1201-1205. Markout = 10s prob-mid (forensic standard)."""
import pandas as pd, numpy as np

M = pd.read_pickle(r"C:\Users\Wenda LOU\research_notes\premove_20261201\maker_fills.pkl")
Z = np.load(r"C:\Users\Wenda LOU\research_notes\premove_20261201\stack_alerts_slim.npz")
DEV = [f"2026{d}" for d in range(1124, 1131)]

def cover(M, C):
    """for each fill: min tier with alert in (t_perp-C, t_perp]; 0 = uncovered"""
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

for C in [2.0, 10.0]:
    M[f"cov{C}"] = cover(M, C)

M["split"] = np.where(M.day.isin(DEV), "dev", "holdout")
M["big_loss"] = M.loss_usd <= -10
M["jump"] = M.perp_fwd_against >= 8

pd.set_option("display.width", 260)

def report(df, who, C):
    cov = df[f"cov{C}"] > 0
    out = []
    for tag, sel in [("all", np.ones(len(df), bool)),
                     ("big_loss", df.big_loss.values),
                     ("jump", df.jump.values)]:
        d = df[sel]
        c = cov[sel]
        if len(d)==0: continue
        sav = -d.loss_usd[c].sum()
        gross_sav = -d.loss_usd[c & (d.loss_usd<0)].sum()
        opp = d.loss_usd[c & (d.loss_usd>0)].sum()
        out.append({"who":who,"grp":tag,"fills":len(d),"cov%":100*c.mean(),
                    "cov_pnl":d.loss_usd[c].sum(),"uncov_pnl":d.loss_usd[~c].sum(),
                    "net_saving":sav,"gross_saving":gross_sav,"opp_cost":opp,
                    "sav/day":sav/d.day.nunique(),
                    "mark_cov":d.loss_ps[c].mean() if c.sum() else np.nan,
                    "mark_uncov":d.loss_ps[~c].mean()})
    return pd.DataFrame(out)

for C in [2.0, 10.0]:
    print(f"\n########## COOLDOWN C={C:.0f}s ##########")
    for sp in ["dev","holdout"]:
        rows = []
        for who in ["QB","Emos"]:
            df = M[(M.who==who)&(M.split==sp)]
            rows.append(report(df, who, C))
        R = pd.concat(rows)
        print(f"\n--- {sp} ---")
        print(R.round(3).to_string(index=False))
    # all five
    rows = [report(M[M.split==sp], "ALL5", C) for sp in ["dev","holdout"]]

# per-day QB net saving trajectory (C=10)
print("\n########## QB per-day (C=10) ##########")
qb = M[M.who=="QB"]
c = qb.cov10 > 0
g = qb.groupby("day").apply(lambda d: pd.Series({
    "fills": len(d), "cov%": 100*(d.cov10>0).mean(),
    "pnl": d.loss_usd.sum(), "saving": -d.loss_usd[d.cov10>0].sum(),
    "net_after": d.loss_usd.sum() + d.loss_usd[d.cov10>0].sum()}), include_groups=False).reset_index()
print(g.round(0).to_string(index=False))
# tier attribution C=10
print("\nQB saving by highest-pre-alert tier (C=10), dev/holdout:")
qb = qb.copy(); qb["covt"] = qb.cov10
for sp in ["dev","holdout"]:
    d = qb[qb.split==sp]
    t = d[d.covt>0].groupby("covt").agg(n=("loss_usd","size"), saving=("loss_usd", lambda s: -s.sum()))
    print(sp); print(t.round(0).to_string())
