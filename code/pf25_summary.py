#!/usr/bin/env python3
"""pf25_summary.py — DEV vs HOLDOUT rollup of pf25_mine.csv with star flags."""
import pandas as pd, numpy as np, os

DEV = ["20260805","20260812","20260819","20260826","20260902","20260909","20260916",
       "20260923","20260930","20261007","20261021","20261028"]
HOLDOUT = ["20261101","20261102","20261103","20261110","20261120","20261201"]

df = pd.read_csv(os.path.expanduser("~/research_notes/pf25/pf25_mine.csv"))
df["day"] = df["day"].astype(str)
df["grp"] = np.where(df.day.isin(DEV), "dev", np.where(df.day.isin(HOLDOUT), "holdout", "other"))

rows = []
for (sig, thr, lab), g in df.groupby(["sig", "thr", "lab"]):
    d = g[g.grp == "dev"]
    h = g[g.grp == "holdout"]
    if not len(d) or not len(h):
        continue
    def agg(x, p="q"):
        return pd.Series(dict(
            n=x[f"n_{p}"].sum() / x["day"].nunique(),
            prec=np.average(x[f"prec_{p}"].fillna(0), weights=x[f"n_{p}"]) if x[f"n_{p}"].sum() else np.nan,
            lift=x[f"lift_{p}"].mean(),
            lmin=x[f"lmin_{p}"].min(),
            days_ge2=(x[f"lift_{p}"] >= 2).mean(),
        ))
    rd, rh = agg(d), agg(h)
    ra, rh_a = agg(d, "a"), agg(h, "a")
    star = (rd["lift"] >= 3 and rh["lift"] >= 3 and rd["days_ge2"] >= 0.7
            and rh["lmin"] >= 1.2 and rd["n"] >= 20 and rh["n"] >= 20)
    rows.append(dict(sig=sig, thr=thr, lab=lab,
                     dev_n=rd["n"], dev_prec=rd["prec"], dev_lift=rd["lift"], dev_min=rd["lmin"],
                     ho_n=rh["n"], ho_prec=rh["prec"], ho_lift=rh["lift"], ho_min=rh["lmin"],
                     all_lift=rh_a["lift"], star=bool(star)))

out = pd.DataFrame(rows).sort_values(["star", "ho_lift"], ascending=[False, False])
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 250)
print(out.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
out.to_csv(os.path.expanduser("~/research_notes/pf25/pf25_summary.csv"), index=False)
