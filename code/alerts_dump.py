"""Dump tier alert bins (suppressed, any-direction) for fill-PnL join. Same stack v3 config.
Output: stack_alerts.npz with per-day alert bin indices + tiers + bin times (perp clock)."""
import pandas as pd, numpy as np, os, time
from numpy.lib.stride_tricks import sliding_window_view

RAW = os.path.expanduser("~/trading/data/raw")
OUT = os.path.expanduser("~/trading/research/premove")
BINW = 0.1; W = 20; SUP = 50; MAXSTALE = 3.0
DAYS = [f"2026{d}" for d in range(1124, 1131)] + [f"202612{dd:02d}" for dd in range(1, 6)]

store = {}
for DAY in DAYS:
    t0 = time.time()
    try:
        perp = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_perp_{DAY}.parquet", columns=["ts","mid","spread","obi_l1","bid1_qty","ask1_qty"])
        okxt = pd.read_parquet(f"{RAW}/perp/OKX_BTC-USDT-SWAP_trades_{DAY}.parquet", columns=["ts","sz","side"])
    except Exception as e:
        print(f"{DAY}: load fail {e}"); continue
    t = perp.ts.values
    keep = np.zeros(len(t), bool)
    T0D = np.floor(t.min()/3600)*3600
    for h in range(24):
        m = (t >= T0D+h*3600) & (t < T0D+(h+1)*3600)
        if m.sum() < 100: continue
        if len(np.unique(np.floor(t[m]/0.2)))/18000 >= 0.90: keep |= m
    perp = perp[keep]
    if len(perp) < 1_000_000: continue
    tmin = max(perp.ts.min(), okxt.ts.min()) + 65
    tmax = min(perp.ts.max(), okxt.ts.max()) - 5
    bins = np.arange(np.ceil(tmin/BINW), np.floor(tmax/BINW)).astype("int64")
    bt = bins*BINW; n = len(bins)
    idx = np.searchsorted(perp.ts.values, bt+BINW, side="right")-1
    good = np.zeros(n, bool); good[idx>=0] = (bt[idx>=0] - perp.ts.values[idx[idx>=0]]) <= MAXSTALE
    def gl(v):
        out = np.full(n, np.nan)
        m2 = idx>=0
        out[m2] = v[idx[m2]]
        out[~good] = np.nan
        return out
    pmid = gl(perp.mid.values)
    pspr = gl(perp.spread.values)
    pob1 = gl(perp.obi_l1.values)
    pb1 = gl(perp.bid1_qty.values); pa1 = gl(perp.ask1_qty.values)
    okt = okxt.ts.values
    totw = np.where(okxt.side=="buy", okxt.sz.values, 0.0) + np.where(okxt.side=="sell", okxt.sz.values, 0.0)
    j = np.clip(np.searchsorted(bt, okt, side="right")-1, 0, n-1)
    totb = np.bincount(j, weights=totw, minlength=n)
    a2 = 1-np.exp(-BINW/2.0)
    tot5 = pd.Series(totb).ewm(alpha=a2, adjust=False).mean().to_numpy()
    fwe = np.concatenate([pmid, np.full(W, np.nan)])
    sw = sliding_window_view(fwe, W)[:n][:, 1:]
    valid = ~np.isnan(sw).any(axis=1) & ~np.isnan(pmid)
    smax = np.where(valid, np.nanmax(np.where(np.isnan(sw),-np.inf,sw),axis=1)-pmid, np.nan)
    smin = np.where(valid, pmid-np.nanmin(np.where(np.isnan(sw),np.inf,sw),axis=1), np.nan)
    rng = np.where(valid, smax+smin, np.nan)
    def drain(q):
        base = np.roll(q, W); base[:W] = np.nan
        return (base - q) / np.where(base > 0, base, np.nan)
    pdr_u, pdr_d = drain(pa1), drain(pb1)
    spr = np.where(np.isnan(pspr), 0.1, pspr)
    bidpx = pmid - spr/2; askpx = pmid + spr/2
    btot = np.where(pb1+pa1>0, pb1+pa1, np.nan)
    micro = (askpx*pb1 + bidpx*pa1)/btot - pmid
    sprmed = np.nanmedian(pspr)
    r5 = pmid - np.roll(pmid,50); r5[:50] = np.nan
    r10 = pmid - np.roll(pmid,100); r10[:100] = np.nan
    S = {}
    S["micro1"] = np.abs(micro) >= 1.0
    S["sprx3"] = pspr >= 3*sprmed
    S["r5"] = np.abs(r5) >= np.nanquantile(np.abs(r5), 0.99)
    S["r10"] = np.abs(r10) >= np.nanquantile(np.abs(r10), 0.99)
    S["hkburst"] = tot5 >= np.nanquantile(tot5, 0.995)
    S["obiflip"] = (pob1>=0.2)&(np.roll(pob1,W)<=-0.2) | (pob1<=-0.2)&(np.roll(pob1,W)>=0.2)
    S["drain30"] = (pdr_u>=0.30)|(pdr_d>=0.30)
    TIER = {1:S["micro1"], 2:S["sprx3"]|S["r5"]|S["r10"], 3:S["hkburst"], 4:S["obiflip"]|S["drain30"]}
    last = {1:-10**9, 2:-10**9, 3:-10**9, 4:-10**9}
    abins = []; atiers = []
    for i in range(n):
        if not valid[i]: continue
        fired = [k for k in (1,2,3,4) if TIER[k][i]]
        if not fired: continue
        k = min(fired)
        if i - last[k] < SUP: continue
        last[k] = i
        abins.append(i); atiers.append(k)
    store[f"{DAY}_ab"] = np.array(abins, dtype="int64")
    store[f"{DAY}_at"] = np.array(atiers, dtype="int8")
    store[f"{DAY}_bt"] = bt.astype("float64")
    print(f"{DAY} ok {time.time()-t0:.0f}s alerts={len(abins)}", flush=True)

np.savez(f"{OUT}/stack_alerts.npz", **store)
print("saved stack_alerts.npz")
