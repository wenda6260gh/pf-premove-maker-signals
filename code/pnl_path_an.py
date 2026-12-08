"""Position-value path curve: per-day MTM pnl of unsettled positions at 10/30/60/120/180/240s + settlement."""
import pandas as pd, numpy as np

R = pd.read_csv(r"C:\Users\Wenda LOU\research_notes\premove_20261201\fill_mtm_path.csv")
DEV = [f"2026{d}" for d in range(1124, 1131)]
R["split"] = np.where(R.day.astype(str).isin(DEV), "dev", "holdout")
HOR = [10,30,60,120,180,240]
pd.set_option("display.width", 300)

rows = []
for who in ["QB","Emos"]:
    for sp in ["dev","holdout"]:
        d = R[(R.who==who)&(R.split==sp)]
        nd = d.day.nunique()
        r = {"who":who,"split":sp,"n_fills":len(d)}
        for H in HOR:
            p = d.mdir*(d[f"mid{H}"]-d.px)*d.amt
            r[f"{H}s"] = p.sum()/nd
            r[f"n{H}"] = int(d[f"mid{H}"].notna().sum())
        r["settle"] = (d.mdir*(d.o-d.px)*d.amt).sum()/nd
        rows.append(r)
T = pd.DataFrame(rows)
cols = ["who","split","n_fills"]+[f"{h}s" for h in HOR]+["settle"]
print("==== $/day MTM by horizon (negative = underwater) ====")
print(T[cols].round(0).to_string(index=False))
print("\nfill coverage per horizon (QB dev):")
d = R[(R.who=="QB")&(R.split=="dev")]
print({h: int(d[f"mid{h}"].notna().sum()) for h in HOR}, "of", len(d))

# chart
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8,4.6), dpi=130)
    xs = [0]+HOR+["settle"]
    style = {("QB","dev"):("gold","QB dev"),("QB","holdout"):("orange","QB holdout"),
             ("Emos","dev"):("tab:red","Emos dev"),("Emos","holdout"):("tab:pink","Emos holdout")}
    for (who,sp),(c,lb) in style.items():
        row = T[(T.who==who)&(T.split==sp)].iloc[0]
        ys = [0]+[row[f"{h}s"] for h in HOR]+[row["settle"]]
        ax.plot(range(len(xs)), ys, marker="o", color=c, label=lb, linewidth=1.8, markersize=4)
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs)
    ax.set_xlabel("seconds after fill (settle = slot settlement)"); ax.set_ylabel("$/day (MTM of positions)")
    ax.set_title("Position-value path: QB hedged leg recovers, Emos real bleed deepens")
    ax.legend(); ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(r"C:\Users\Wenda LOU\tmp\pos_path.png", bbox_inches="tight")
    print("\nsaved pos_path.png")
except Exception as e:
    print("chart skipped:", e)
