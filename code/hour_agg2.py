"""Hour aggregation v2: per-hour lift with alert counts, sessions, low-n handled."""
import pandas as pd, numpy as np, os
OUT = os.path.expanduser("~/trading/research/premove")
H = pd.read_csv(f"{OUT}/extra_by_hour.csv")
tot = H.groupby(["sig","hour"]).agg(n=("n","sum"), prec12=("prec12","mean"),
    prec20=("prec20","mean"), base12=("base12","mean"), base20=("base20","mean")).reset_index()
tot["lift12"] = tot.prec12/tot.base12

hi = ["obiflip","drain30","p_obimom","k_obiflip","s_obi50","k_obi30","pf_obi30","pf_ti300"]
lo = ["sprx3","micro_1$","hk_burst","hk_imb2","hk_accel","hk_imb10","hk_pf5","okx2s500","k_ti30"]
pd.set_option("display.width", 320)

print("===== HIGH-FREQ: quiet lift12 by UTC hour (n>=1000) =====")
p = tot[(tot.n>=1000)&tot.sig.isin(hi)].pivot_table(index="sig",columns="hour",values="lift12").reindex(hi)
print(p.round(2).to_string())
print("\n===== LOW-FREQ: quiet prec12(%) by UTC hour (n>=30), with n in parens =====")
for s in lo:
    g = tot[(tot.sig==s)&(tot.n>=30)].set_index("hour")
    if not len(g): print(f"{s}: (no cells n>=30)"); continue
    line = " ".join(f"{h}:{g.loc[h,'prec12']*100:.1f}%({int(g.loc[h,'n'])})" for h in g.index)
    wlift = np.average(g.prec12, weights=g.n)/np.average(g.base12, weights=g.n)
    print(f"{s:10s} wl={wlift:.2f}  {line}")

def sess(h): return "AS(0-6)" if h<7 else ("EU(7-12)" if h<13 else ("US(13-18)" if h<19 else "LX(19-23)"))
tot["sess"] = tot.hour.map(sess)
print("\n===== session rollup (quiet) =====")
S = tot.groupby(["sig","sess"]).apply(lambda g: pd.Series({
    "n": g.n.sum(),
    "prec12": np.average(g.prec12, weights=g.n),
    "base12": np.average(g.base12, weights=g.n)}), include_groups=False).reset_index()
S["lift12"] = S.prec12/S.base12
allk = hi+lo
P = S[S.sig.isin(allk)&(S.n>=100)].pivot_table(index="sig",columns="sess",values="lift12").reindex(allk)
print(P.round(2).to_string())
