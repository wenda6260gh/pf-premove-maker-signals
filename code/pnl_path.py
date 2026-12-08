"""Position-value path: per-fill MTM pnl at horizons 10/30/60/120/180/240s (capped at slot end-1s) + settlement.
QB+Emos BTC5m maker fills, 12 days. Output fill_mtm_path.csv."""
import pandas as pd, numpy as np, os, time

RAW = os.path.expanduser("~/trading/data/raw")
FILLS = "/Volumes/ARCHIVE/scratch/obi_tlx/fills"
OUT = os.path.expanduser("~/trading/research/premove")
DAYS = [f"2026{d}" for d in range(1124, 1131)] + [f"202612{dd:02d}" for dd in range(1, 6)]
PM2PERP = 0.550
MAKERS = {"0x5e498154448608c826e005c93533b827cbb6377e":"QB",
          "0x7d32c568a9bea1714036972601c51f4902c67091":"Emos"}
HOR = [10,30,60,120,180,240]

O = pd.read_csv(f"{OUT}/slot_outcomes.csv")
O = O[~O.stale][["day","st","o"]]

rows = []
for DAY in DAYS:
    t0 = time.time()
    try:
        F = pd.read_parquet(f"{FILLS}/{DAY}.parquet")
        obi = pd.read_parquet(f"{RAW}/updown/btc5m_obi_{DAY}.parquet", columns=["ts","up_bid","up_ask"])
    except Exception as e:
        print(f"{DAY}: load fail {e}"); continue
    F["who"] = F.maker.map(MAKERS)
    mine = F[F.who.notna()].copy().reset_index(drop=True)
    if len(mine)==0: continue
    slot = np.floor(obi.ts.to_numpy()/300).astype("int64")*300
    sec = np.floor(obi.ts.to_numpy()).astype("int64")
    ub = obi.up_bid.to_numpy(); ua = obi.up_ask.to_numpy()
    midv = np.where((ub>0)&(ua>0), (ub+ua)/2, np.nan)
    order = np.lexsort((sec, slot))
    slot_s, sec_s, mid_s = slot[order], sec[order], midv[order]
    key = slot_s*np.int64(10**10) + sec_s
    lastmask = np.ones(len(key), bool); lastmask[:-1] = key[1:] != key[:-1]
    li = np.where(lastmask)[0]
    slot_l, sec_l, mid_l = slot_s[li], sec_s[li], mid_s[li]
    gm = {}
    uslot = np.unique(slot_l)
    starts = np.searchsorted(slot_l, uslot); ends = np.searchsorted(slot_l, uslot, side="right")
    for u, a, b in zip(uslot, starts, ends):
        gm[int(u)] = (sec_l[a:b], mid_l[a:b])

    mine["csec"] = (mine.ts.values/1e6).astype("int64")
    mine["pxamt"] = mine.px*mine.amt
    g1 = mine.groupby(["st","csec"]).agg(s_pxamt=("pxamt","sum"), s_amt=("amt","sum"))
    fv = (g1.s_pxamt/g1.s_amt).rename("fpx")
    lags = {}
    for sl, g in fv.groupby(level=0):
        secs = g.index.get_level_values(1).to_numpy(); px = g.to_numpy()
        mm = gm.get(int(sl))
        if mm is None: continue
        msec, mval = mm
        best=(0,0.0)
        for L in range(-5,36):
            pos = np.searchsorted(msec, secs+L)
            okm = (pos<len(msec)) & (msec[np.clip(pos,0,len(msec)-1)]==secs+L)
            if okm.sum()<30: continue
            a,b = px[okm], mval[pos[okm]]
            if np.std(a)<1e-6 or np.std(b)<1e-6: continue
            c = float(np.corrcoef(a,b)[0,1])
            if c>best[1]: best=(L,c)
        if best[1]>=0.5: lags[sl]=best[0]
    mine["lag"] = mine.st.map(lags)
    mine = mine[mine.lag.notna()].reset_index(drop=True)
    mine["pm_sec"] = mine.csec + mine.lag
    mine["mdir"] = -np.where(mine.tside=="buy",1.0,-1.0)*np.where(mine.mirrored,-1.0,1.0)

    out = mine[["who","st","pm_sec","px","amt","mdir"]].copy()
    for H in HOR:
        v = np.full(len(out), np.nan)
        for sl, gidx in out.groupby("st").groups.items():
            mm = gm.get(int(sl))
            if mm is None: continue
            msec, mval = mm
            tgt = np.minimum(out.loc[gidx,"pm_sec"].values + H, int(sl)+299)
            p = np.searchsorted(msec, tgt, side="right")-1
            ok = p>=0
            vv = np.full(len(gidx), np.nan); vv[ok] = mval[p[ok]]
            v[out.index.get_indexer(gidx)] = vv
        out[f"mid{H}"] = v
    oj = O[O.day==int(DAY)][["st","o"]]
    out = out.merge(oj, on="st", how="left")
    out["day"] = DAY
    rows.append(out)
    print(f"{DAY} ok {time.time()-t0:.0f}s fills={len(out)}", flush=True)

R = pd.concat(rows, ignore_index=True)
R.to_csv(f"{OUT}/fill_mtm_path.csv", index=False)
print("saved fill_mtm_path.csv", R.shape)
