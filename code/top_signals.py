"""Top-signal deep dive: micro thresholds, co-fire, OR-combos, conditional incrementality."""
import pandas as pd, numpy as np, os, time
from numpy.lib.stride_tricks import sliding_window_view

RAW = os.path.expanduser("~/trading/data/raw")
OUT = os.path.expanduser("~/trading/research/premove")
BINW = 0.1; W = 20; SUPPRESS = 50
DAYS = [f"2026{d}" for d in range(1123, 1131)] + [f"202612{dd:02d}" for dd in range(1, 8)]
SPOT_SHIFT = 0.050

rows = []
cofire = {d: {} for d in ["20261125","20261128","20261202","20261205"]}  # sample days

for DAY in DAYS:
    t0 = time.time()
    try:
        perp = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_perp_{DAY}.parquet", columns=["ts","mid","spread","obi_l1","bid1_qty","ask1_qty"])
        spot = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_spot_{DAY}.parquet", columns=["ts","mid","bid1_qty","ask1_qty"])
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
    spot["ts"] = spot.ts + SPOT_SHIFT
    tmin = max(perp.ts.min(), spot.ts.min(), okxt.ts.min()) + 65
    tmax = min(perp.ts.max(), spot.ts.max(), okxt.ts.max()) - 5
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
    okt = okxt.ts.values
    okcs = np.concatenate([[0.0], np.cumsum(okxt.sz.values*np.where(okxt.side=="buy",1.0,-1.0))])
    posE = np.searchsorted(okt, bt+BINW, side="right")
    net2s = okcs[np.clip(posE,0,len(okcs)-1)] - okcs[np.clip(posE-20,0,len(okcs)-1)]
    ext = np.concatenate([pmid, np.full(600, np.nan)])
    rv60 = np.nanstd(np.where(np.isnan(np.diff(sliding_window_view(ext,600)[:n],axis=1)),0,np.diff(sliding_window_view(ext,600)[:n],axis=1)),axis=1)
    quiet = rv60 < np.nanmedian(rv60)
    fwe = np.concatenate([pmid, np.full(W, np.nan)])
    sw = sliding_window_view(fwe, W)[:n][:, 1:]
    full = ~np.isnan(sw).any(axis=1) & ~np.isnan(pmid)
    smax = np.where(full, np.nanmax(np.where(np.isnan(sw),-np.inf,sw),axis=1)-pmid, np.nan)
    smin = np.where(full, pmid-np.nanmin(np.where(np.isnan(sw),np.inf,sw),axis=1), np.nan)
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
    for fr in [0.20, 0.25, 0.35, 0.50]:
        SIG[f"micro_s{fr:g}"] = np.where(micro>=fr*spr,1,np.where(micro<=-fr*spr,-1,0))
    for fx in [0.6, 1.0, 1.5, 2.0]:
        SIG[f"micro_{fx:g}$"] = np.where(micro>=fx,1,np.where(micro<=-fx,-1,0))
    for k in [1.5, 2.0, 3.0]:
        SIG[f"sprx{k:g}"] = np.where(pspr>=k*sprmed, np.where(pob1>=0,1,-1), 0)
    SIG["obiflip"] = np.where((pob1>=0.2)&(np.roll(pob1,W)<=-0.2),1,np.where((pob1<=-0.2)&(np.roll(pob1,W)>=0.2),-1,0))
    SIG["drain30"] = np.where(pdr_u>=0.30,1,np.where(pdr_d>=0.30,-1,0))
    SIG["okx2s500"] = np.where(net2s>=500,1,np.where(net2s<=-500,-1,0))

    # OR combos (same-sign union)
    def OR(a, b):
        return np.where((a==1)|(b==1),1,np.where((a==-1)|(b==-1),-1,0))
    SIG["micro25_OR_sprx2"] = OR(SIG["micro_s0.25"], SIG["sprx2"])
    SIG["micro25_OR_flip"]  = OR(SIG["micro_s0.25"], SIG["obiflip"])
    SIG["sprx2_OR_flip"]    = OR(SIG["sprx2"], SIG["obiflip"])

    day_masks = {}
    for name, s in SIG.items():
        for regime, regm in [("quiet", quiet), ("all", np.ones(n,bool))]:
            mask = (s != 0) & valid & regm
            sup = np.zeros(n, bool); last = -SUPPRESS
            for i in np.where(mask)[0]:
                if i - last >= SUPPRESS: sup[i] = True; last = i
            ii = np.where(sup)[0]
            A = (sw[ii] - pmid[ii,None]) * s[ii,None]
            mv = np.nanmax(A, axis=1)
            rows.append({"day":DAY,"sig":name,"regime":regime,"n":int(sup.sum()),
                         "prec12": float((mv>=12).mean()) if len(ii) else np.nan,
                         "prec20": float((mv>=20).mean()) if len(ii) else np.nan,
                         "base12": float(((np.maximum(smax,smin)>=12)&valid&regm).mean()),
                         "base20": float(((np.maximum(smax,smin)>=20)&valid&regm).mean()),
                         "med_mv": float(np.nanmedian(mv)) if len(ii) else np.nan})
        if DAY in cofire:
            day_masks[name] = (s != 0) & valid & quiet
    if DAY in cofire:
        # co-fire jaccard on quiet masks
        names = list(day_masks)
        J = pd.DataFrame(index=names, columns=names, dtype=float)
        for a in names:
            for b in names:
                A, B = day_masks[a], day_masks[b]
                u = (A|B).sum()
                J.loc[a,b] = (A&B).sum()/u if u else np.nan
        cofire[DAY] = J
    print(f"{DAY} ok {time.time()-t0:.0f}s", flush=True)

R = pd.DataFrame(rows)
R.to_csv(f"{OUT}/top_signals.csv", index=False)
S = R.groupby(["sig","regime"]).agg(n=("n","sum"), prec12=("prec12","mean"), prec20=("prec20","mean"),
    base12=("base12","mean"), base20=("base20","mean"), med_mv=("med_mv","mean"),
    p12_min=("prec12","min"), days=("day","nunique")).reset_index()
S["alerts_day"] = (S["n"]/S["days"]).round(0)
S["lift12"] = (S["prec12"]/S["base12"]).round(2)
S["lift20"] = (S["prec20"]/S["base20"]).round(2)
pd.set_option("display.width", 240)
for reg in ["quiet","all"]:
    print(f"\n===== {reg.upper()} =====")
    print(S[S.regime==reg].sort_values("lift20", ascending=False)[["sig","alerts_day","prec12","lift12","prec20","lift20","med_mv","p12_min","days"]].to_string(index=False))
for d, J in cofire.items():
    if isinstance(J, pd.DataFrame) and len(J):
        print(f"\nco-fire Jaccard quiet {d} (top):")
        print(J.loc[["micro_s0.25","micro_1$","sprx2","obiflip","drain30","okx2s500"],["micro_s0.25","micro_1$","sprx2","obiflip","drain30","okx2s500"]].round(2).to_string())
