"""Slot outcomes for actual-settlement PnL: o = 1 if perp mid at slot end > at slot start (BN perp proxy for Chainlink).
Outputs slot_outcomes.csv: day, st, o, px0, px1, t0_used, t1_used, stale_flag."""
import pandas as pd, numpy as np, os, time

RAW = os.path.expanduser("~/trading/data/raw")
OUT = os.path.expanduser("~/trading/research/premove")
DAYS = [f"2026{d}" for d in range(1124, 1131)] + [f"202612{dd:02d}" for dd in range(1, 6)]
rows = []

for DAY in DAYS:
    t0 = time.time()
    try:
        perp = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_perp_{DAY}.parquet", columns=["ts","mid"])
    except Exception as e:
        print(f"{DAY}: load fail {e}"); continue
    t = perp.ts.values; m = perp.mid.values
    slots = np.arange(np.ceil(t.min()/300)*300, np.floor(t.max()/300)*300, 300)
    for st in slots:
        i0 = np.searchsorted(t, st, side="left")
        i1 = np.searchsorted(t, st+300, side="left")
        if i0 >= len(t) or i1 >= len(t): continue
        px0, px1 = m[i0], m[i1]
        stale = (t[i0]-st > 10) or (t[i1]-(st+300) > 10) or (t[i1]-t[i0] < 290)
        if np.isnan(px0) or np.isnan(px1): continue
        rows.append({"day":DAY,"st":int(st),"o":int(px1>px0),"px0":px0,"px1":px1,
                     "t0":t[i0],"t1":t[i1],"stale":bool(stale)})
    print(f"{DAY} ok {time.time()-t0:.0f}s slots={len(slots)}", flush=True)

R = pd.DataFrame(rows)
R.to_csv(f"{OUT}/slot_outcomes.csv", index=False)
print(R.groupby("day").agg(slots=("o","size"), up_rate=("o","mean"), stale=("stale","sum")).to_string())
