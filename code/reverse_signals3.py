"""Reverse signals v3: threshold ladder + quiet regime + persistence, application view."""
import pandas as pd, numpy as np, os, time
from numpy.lib.stride_tricks import sliding_window_view

RAW = os.path.expanduser("~/trading/data/raw")
OUT = os.path.expanduser("~/trading/research/premove")
BINW = 0.1; W = 20; SUPPRESS = 50
DAYS = [f"2026{d}" for d in range(1123, 1131)] + [f"202612{dd:02d}" for dd in range(1, 8)]
SPOT_SHIFT = 0.050

LADDER = [
    ("d10",        dict(d=0.10, f=0,    ti=0.0, persist=1)),
    ("d20",        dict(d=0.20, f=0,    ti=0.0, persist=1)),
    ("d30",        dict(d=0.30, f=0,    ti=0.0, persist=1)),
    ("d10f200",    dict(d=0.10, f=200,  ti=0.0, persist=1)),
    ("d20f200",    dict(d=0.20, f=200,  ti=0.0, persist=1)),
    ("d30f200",    dict(d=0.30, f=200,  ti=0.0, persist=1)),
    ("d20f500",    dict(d=0.20, f=500,  ti=0.0, persist=1)),
    ("d30f500",    dict(d=0.30, f=500,  ti=0.0, persist=1)),
    ("d30f1000",   dict(d=0.30, f=1000, ti=0.0, persist=1)),
    ("d30f500ti",  dict(d=0.30, f=500,  ti=0.10, persist=1)),
    ("d20f500p3",  dict(d=0.20, f=500,  ti=0.0, persist=3)),
    ("d30f500p3",  dict(d=0.30, f=500,  ti=0.0, persist=3)),
]
THRS = [12.0, 20.0]

rows = []
for DAY in DAYS:
    t0 = time.time()
    try:
        perp = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_perp_{DAY}.parquet", columns=["ts","mid","bid1_qty","ask1_qty"])
        spot = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_spot_{DAY}.parquet", columns=["ts","mid","bid1_qty","ask1_qty","ti_30s"])
        okx = pd.read_parquet(f"{RAW}/perp/OKX_BTC-USDT-SWAP_trades_{DAY}.parquet", columns=["ts","sz","side"])
    except Exception as e:
        print(f"{DAY}: load fail"); continue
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
    tmin = max(perp.ts.min(), spot.ts.min(), okx.ts.min()) + 65
    tmax = min(perp.ts.max(), spot.ts.max(), okx.ts.max()) - 5
    bins = np.arange(np.ceil(tmin/BINW), np.floor(tmax/BINW)).astype("int64")
    bt = bins*BINW
    def gl(t, v):
        idx = np.searchsorted(t, bt+BINW, side="right")-1
        out = np.full(len(bins), np.nan); m = idx>=0
        out[m] = v[idx[m]]; return out
    pmid = gl(perp.ts.values, perp.mid.values)
    pbq  = gl(perp.ts.values, perp.bid1_qty.values)
    paq  = gl(perp.ts.values, perp.ask1_qty.values)
    sbq  = gl(spot.ts.values, spot.bid1_qty.values)
    saq  = gl(spot.ts.values, spot.ask1_qty.values)
    sti  = gl(spot.ts.values, spot.ti_30s.values)
    okt = okx.ts.values
    okcs = np.concatenate([[0.0], np.cumsum(okx.sz.to_numpy()*np.where(okx.side=="buy",1.0,-1.0))])
    pos = np.searchsorted(okt, bt+BINW, side="right")
    okf = okcs[np.clip(pos,0,len(okcs)-1)] - okcs[np.clip(pos-W,0,len(okcs)-1)]
    # 60s realized vol for quiet regime
    ext = np.concatenate([pmid, np.full(600, np.nan)])
    sw60 = sliding_window_view(ext, 600)[:len(bins)]
    r1 = np.diff(sw60, axis=1)
    rv60 = np.nanstd(np.where(np.isnan(r1), 0, r1), axis=1)
    quiet = rv60 < np.nanmedian(rv60)

    def drain(q):
        base = np.roll(q, W); base[:W] = np.nan
        return (base - q) / np.where(base > 0, base, np.nan)
    pdr_u, pdr_d = drain(paq), drain(pbq)
    sdr_u, sdr_d = drain(saq), drain(sbq)

    fw = np.concatenate([pmid, np.full(W, np.nan)])
    sw = sliding_window_view(fw, W)[:len(bins)][:, 1:]
    full = ~np.isnan(sw).any(axis=1) & ~np.isnan(pmid)
    smax = np.where(full, np.nanmax(np.where(np.isnan(sw),-np.inf,sw),axis=1) - pmid, np.nan)
    smin = np.where(full, pmid - np.nanmin(np.where(np.isnan(sw),np.inf,sw),axis=1), np.nan)
    valid = full

    for name, p in LADDER:
        up = (pdr_u>=p["d"]) & (sdr_u>=p["d"])
        dn = (pdr_d>=p["d"]) & (sdr_d>=p["d"])
        if p["f"]:
            up &= okf >= p["f"]; dn &= okf <= -p["f"]
        if p["ti"]:
            up &= sti >= p["ti"]; dn &= sti <= -p["ti"]
        s = np.where(up, 1, np.where(dn, -1, 0))
        if p["persist"] > 1:
            k = p["persist"]
            cnt = np.zeros(len(s), "int64")
            for sh in range(k):
                cnt += np.roll(s, sh)
            s = np.where(cnt >= k, 1, np.where(cnt <= -k, -1, 0))
        for regime, regm in [("all", np.ones(len(s), bool)), ("quiet", quiet)]:
            mask = (s != 0) & valid & regm
            sup = np.zeros(len(s), bool); last = -SUPPRESS
            for i in np.where(mask)[0]:
                if i - last >= SUPPRESS: sup[i] = True; last = i
            ii = np.where(sup)[0]
            A = (sw[ii] - pmid[ii,None]) * s[ii,None]
            mv = np.nanmax(A, axis=1)
            r = {"day": DAY, "sig": name, "regime": regime, "n_sup": int(sup.sum())}
            for thr in THRS:
                r[f"prec_{thr:g}"] = float((mv >= thr).mean()) if len(ii) else np.nan
                r[f"base_{thr:g}"] = float(((np.maximum(smax,smin)>=thr) & valid & regm).mean())
            r["med_mv"] = float(np.nanmedian(mv)) if len(ii) else np.nan
            rows.append(r)
    print(f"{DAY} ok {time.time()-t0:.0f}s", flush=True)

R = pd.DataFrame(rows)
R.to_csv(f"{OUT}/reverse_ladder.csv", index=False)
S = R.groupby(["sig","regime"]).agg(n=("n_sup","sum"),
    prec12=("prec_12","mean"), base12=("base_12","mean"),
    prec20=("prec_20","mean"), base20=("base_20","mean"),
    med_mv=("med_mv","mean"), days=("day","nunique")).reset_index()
S["alerts_per_day"] = (S["n"]/S["days"]).round(0)
pd.set_option("display.width", 220)
print(S.to_string(index=False))
