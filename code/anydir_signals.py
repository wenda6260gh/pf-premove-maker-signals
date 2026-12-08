"""Any-direction precision for vol-burst style signals (maker protection: pull BOTH sides).
For each alert, measure max |move| >= thr within 2s regardless of direction."""
import pandas as pd, numpy as np, os, time
from numpy.lib.stride_tricks import sliding_window_view

RAW = os.path.expanduser("~/trading/data/raw")
OUT = os.path.expanduser("~/trading/research/premove")
BINW = 0.1; W = 20; SUPPRESS = 50
DAYS = [f"2026{d}" for d in range(1123, 1131)] + [f"202612{dd:02d}" for dd in range(1, 8)]
SPOT_SHIFT = 0.050
THRS = [12.0, 20.0]
rows = []

for DAY in DAYS:
    t0 = time.time()
    try:
        perp = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_perp_{DAY}.parquet", columns=["ts","mid","spread","obi_l1","bid1_qty","ask1_qty"])
        okxt = pd.read_parquet(f"{RAW}/perp/OKX_BTC-USDT-SWAP_trades_{DAY}.parquet", columns=["ts","sz","side"])
    except Exception:
        continue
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
    def gl(t, v):
        idx = np.searchsorted(t, bt+BINW, side="right")-1
        out = np.full(n, np.nan); m = idx>=0
        out[m] = v[idx[m]]; return out
    pmid = gl(perp.ts.values, perp.mid.values)
    pspr = gl(perp.ts.values, perp.spread.values)
    pob1 = gl(perp.ts.values, perp.obi_l1.values)
    pb1 = gl(perp.ts.values, perp.bid1_qty.values); pa1 = gl(perp.ts.values, perp.ask1_qty.values)
    # okx trade burst (hawkes total tau=2s)
    okt = okxt.ts.values
    okbuy = np.where(okxt.side=="buy", okxt.sz.values, 0.0); oksell = np.where(okxt.side=="sell", okxt.sz.values, 0.0)
    j = np.clip(np.searchsorted(bt, okt, side="right")-1, 0, n-1)
    totb = np.bincount(j, weights=okbuy+oksell, minlength=n)
    a = 1-np.exp(-BINW/2.0)
    tot5 = pd.Series(totb).ewm(alpha=a, adjust=False).mean().to_numpy()
    ext = np.concatenate([pmid, np.full(600, np.nan)])
    rv60 = np.nanstd(np.where(np.isnan(np.diff(sliding_window_view(ext,600)[:n],axis=1)),0,np.diff(sliding_window_view(ext,600)[:n],axis=1)),axis=1)
    quiet = rv60 < np.nanmedian(rv60)
    fwe = np.concatenate([pmid, np.full(W, np.nan)])
    sw = sliding_window_view(fwe, W)[:n][:, 1:]
    full = ~np.isnan(sw).any(axis=1) & ~np.isnan(pmid)
    rng = np.where(full, np.nanmax(np.where(np.isnan(sw),-np.inf,sw),axis=1)-np.nanmin(np.where(np.isnan(sw),np.inf,sw),axis=1), np.nan)
    valid = full
    def drain(q):
        base = np.roll(q, W); base[:W] = np.nan
        return (base - q) / np.where(base > 0, base, np.nan)
    pdr_u, pdr_d = drain(pa1), drain(pb1)
    spr = np.where(np.isnan(pspr), 0.1, pspr)
    bidpx = pmid - spr/2; askpx = pmid + spr/2
    btot = np.where(pb1+pa1>0, pb1+pa1, np.nan)
    micro = (askpx*pb1 + bidpx*pa1)/btot - pmid
    sprmed = np.nanmedian(pspr)
    SIG = {}
    SIG["any_hkburst"] = (tot5 >= np.nanquantile(tot5, 0.995)).astype(int)
    SIG["any_sprx3"] = (pspr >= 3*sprmed).astype(int)
    SIG["any_micro1"] = (np.abs(micro) >= 1.0).astype(int)
    SIG["any_obiflip"] = ((pob1>=0.2)&(np.roll(pob1,W)<=-0.2) | (pob1<=-0.2)&(np.roll(pob1,W)>=0.2)).astype(int)
    SIG["any_drain30"] = ((pdr_u>=0.30)|(pdr_d>=0.30)).astype(int)
    SIG["any_hkburst_q99"] = (tot5 >= np.nanquantile(tot5, 0.99)).astype(int)
    for name, s in SIG.items():
        for regime, regm in [("quiet", quiet), ("all", np.ones(n,bool))]:
            mask = (s != 0) & valid & regm
            sup = np.zeros(n, bool); last = -SUPPRESS
            for i in np.where(mask)[0]:
                if i - last >= SUPPRESS: sup[i] = True; last = i
            ii = np.where(sup)[0]
            r = {"day":DAY,"sig":name,"regime":regime,"n":int(sup.sum())}
            for thr in THRS:
                r[f"prec_{thr:g}"] = float((rng[ii]>=thr).mean()) if len(ii) else np.nan
                r[f"base_{thr:g}"] = float(((rng>=thr)&valid&regm).mean())
            rows.append(r)
    print(f"{DAY} ok {time.time()-t0:.0f}s", flush=True)

R = pd.DataFrame(rows)
R.to_csv(f"{OUT}/anydir_all.csv", index=False)
S = R.groupby(["sig","regime"]).agg(n=("n","sum"),
    prec12=("prec_12","mean"), base12=("base_12","mean"),
    prec20=("prec_20","mean"), base20=("base_20","mean"),
    days=("day","nunique")).reset_index()
S["alerts_day"] = (S["n"]/S["days"]).round(0)
S["lift12"] = (S["prec12"]/S["base12"]).round(2)
S["lift20"] = (S["prec20"]/S["base20"]).round(2)
pd.set_option("display.width", 240)
for reg in ["quiet","all"]:
    print(f"\n===== ANY-DIRECTION {reg.upper()} =====")
    print(S[S.regime==reg].sort_values("lift20", ascending=False)[["sig","alerts_day","prec12","lift12","prec20","lift20","days"]].to_string(index=False))
print("\nsaved anydir_all.csv")
