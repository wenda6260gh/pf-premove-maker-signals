"""Aggregate extra_by_hour.csv -> per-hour precision table (quiet regime)."""
import pandas as pd, numpy as np, os
OUT = os.path.expanduser("~/trading/research/premove")
H = pd.read_csv(f"{OUT}/extra_by_hour.csv")
tot = H.groupby(["sig","hour"]).agg(n=("n","sum"), prec12=("prec12","mean"),
    prec20=("prec20","mean"), base12=("base12","mean"), base20=("base20","mean")).reset_index()
key = ["sprx3","micro_1$","drain30","obiflip","okx2s500","hk_burst","hk_imb2","hk_accel","p_obimom","k_obiflip","s_obi50"]
pd.set_option("display.width", 300)
piv = tot[(tot.n>=300) & tot.sig.isin(key)].pivot_table(index="sig", columns="hour", values="prec12")
piv = piv.reindex([s for s in key if s in piv.index])
print("===== QUIET prec12 (%) by UTC hour, n>=300 =====")
print((piv*100).round(1).to_string())
print("\nbaseline base12 (%) by hour (quiet):")
pb = tot.groupby("hour")[["base12","base20"]].mean()
print((pb*100).round(2).to_string())
# session rollup
def sess(h):
    return "AS" if h<7 else ("EU" if h<13 else ("US" if h<19 else "LX"))
tot["sess"] = tot.hour.map(sess)
S = tot[tot.sig.isin(key)].groupby(["sig","sess"]).apply(
    lambda g: pd.Series({"n":g.n.sum(), "prec12":np.average(g.prec12, weights=g.n)})).reset_index()
print("\n===== QUIET prec12 (%) by session (AS<7 EU<13 US<19 LX>=19) =====")
print((S.pivot_table(index="sig", columns="sess", values="prec12")*100).round(1).to_string())
print("\nbase12 by session:")
print((tot.groupby("sess")[["base12","base20"]].mean()*100).round(2).to_string())
