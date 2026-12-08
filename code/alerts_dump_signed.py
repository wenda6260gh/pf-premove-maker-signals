"""Dump SIGNED tier alert bins for sided-skip PnL. Sign = predicted perp-mid direction (+1 up).
T1 micro1: sign(micro). T2: sprx3 sign(pob1); r5/r10 = -sign(r) (fade). T3 hkburst: sign(lam_buy-lam_sell).
T4: obiflip sign(pob1); drain30 +1 if ask drained else -1. Suppression 5s per tier, first-fired sign wins."""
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
    okbuy = np.where(okxt.side=="buy", okxt.sz.values, 0.0); oksell = np.where(okxt.side=="sell", okxt.sz.values, 0.0)
    j = np.clip(np.searchsorted(bt, okt, side="right")-1, 0, n-1)
    bb = np.bincount(j, weights=okbuy, minlength=n); sb = np.bincount(j, weights=oksell, minlength=n)
    a2 = 1-np.exp(-BINW/2.0)
    lb = pd.Series(bb).ewm(alpha=a2, adjust=False).mean().to_numpy()
    ls = pd.Series(sb).ewm(alpha=a2, adjust=False).mean().to_numpy()
    dl = lb - ls
    fwe = np.concatenate([pmid, np.full(W, np.nan)])
    sw = sliding_window_view(fwe, W)[:n][:, 1:]
    valid = ~np.isnan(sw).any(axis=1) & ~np.isnan(pmid)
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

    M = {}
    M[1] = np.where(np.abs(micro)>=1.0, np.sign(micro), 0)
    sg2 = np.where(pspr>=3*sprmed, np.sign(pob1), 0)
    sg2 = np.where(sg2==0, np.where(np.abs(r5)>=np.nanquantile(np.abs(r5),0.99), -np.sign(r5), 0), sg2)
    sg2 = np.where(sg2==0, np.where(np.abs(r10)>=np.nanquantile(np.abs(r10),0.99), -np.sign(r10), 0), sg2)
    M[2] = sg2
    M[3] = np.where((lb+ls) >= np.nanquantile(lb+ls, 0.995), np.sign(dl), 0)
    sg4 = np.where((pob1>=0.2)&(np.roll(pob1,W)<=-0.2), 1, np.where((pob1<=-0.2)&(np.roll(pob1,W)>=0.2), -1, 0))
    sg4 = np.where(sg4==0, np.where(pdr_u>=0.30, 1, np.where(pdr_d>=0.30, -1, 0)), sg4)
    M[4] = sg4
    for k in (1,2,3,4):
        s = M[k]
        last = -10**9; ab=[]; asn=[]
        for i in np.where(s!=0)[0]:
            if not valid[i]: continue
            if i - last < SUP: continue
            last = i; ab.append(i); asn.append(int(s[i]))
        store[f"{DAY}_t{k}_ab"] = np.array(ab, dtype="int64")
        store[f"{DAY}_t{k}_sg"] = np.array(asn, dtype="int8")
    store[f"{DAY}_t0"] = np.array([bt[0]])
    print(f"{DAY} ok {time.time()-t0:.0f}s", flush=True)

np.savez(f"{OUT}/stack_alerts_signed.npz", **store)
print("saved stack_alerts_signed.npz")
