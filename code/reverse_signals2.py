"""Reverse direction v2: P(move | signal) + conditional sizes + time-to-move. All clean days."""
import pandas as pd, numpy as np, os, sys, json, time
from numpy.lib.stride_tricks import sliding_window_view

RAW = os.path.expanduser("~/trading/data/raw")
OUT = os.path.expanduser("~/trading/research/premove")
BINW = 0.1
DAYS = [f"2026{d}" for d in range(1123, 1131)] + [f"202612{dd:02d}" for dd in range(1, 8)]
SPOT_SHIFT = 0.050
DRAIN_THR = 0.10
FLOW_THR = 200.0
TI_THR = 0.15
MOVE_THRS = [8.0, 12.0, 20.0]
SUPPRESS = 50
W = 20

results = []
alert_store = {"any2": [], "all3": [], "okx200": [], "perp_drain": []}

for DAY in DAYS:
    t0 = time.time()
    try:
        perp = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_perp_{DAY}.parquet", columns=["ts","mid","bid1_qty","ask1_qty"])
        spot = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_spot_{DAY}.parquet", columns=["ts","mid","bid1_qty","ask1_qty","ti_30s"])
        okx = pd.read_parquet(f"{RAW}/perp/OKX_BTC-USDT-SWAP_trades_{DAY}.parquet", columns=["ts","sz","side"])
    except Exception as e:
        print(f"{DAY}: load fail {e}"); continue
    t = perp.ts.values
    keep = np.zeros(len(t), dtype=bool)
    T0D = np.floor(t.min()/3600)*3600
    for h in range(24):
        m = (t >= T0D+h*3600) & (t < T0D+(h+1)*3600)
        if m.sum() < 100: continue
        th = t[m]
        if len(np.unique(np.floor(th/0.2)))/18000 >= 0.90:
            keep |= m
    perp = perp[keep]
    if len(perp) < 1_000_000:
        print(f"{DAY}: insufficient clean perp"); continue
    spot["ts"] = spot.ts + SPOT_SHIFT
    tmin = max(perp.ts.min(), spot.ts.min(), okx.ts.min()) + 5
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
    oksgn = np.where(okx.side=="buy", 1.0, -1.0)
    okcs = np.concatenate([[0.0], np.cumsum(okx.sz.to_numpy()*oksgn)])
    pos = np.searchsorted(okt, bt+BINW, side="right")
    okf = okcs[np.clip(pos,0,len(okcs)-1)] - okcs[np.clip(pos-W,0,len(okcs)-1)]

    def drain(q):
        base = np.roll(q, W); base[:W] = np.nan
        return (base - q) / np.where(base > 0, base, np.nan)
    pdr_u, pdr_d = drain(paq), drain(pbq)
    sdr_u, sdr_d = drain(saq), drain(sbq)

    ext = np.concatenate([pmid, np.full(W, np.nan)])
    sw = sliding_window_view(ext, W)[:len(bins)][:, 1:]
    full = ~np.isnan(sw).any(axis=1) & ~np.isnan(pmid)
    smax = np.where(full, np.nanmax(np.where(np.isnan(sw), -np.inf, sw), axis=1) - pmid, np.nan)
    smin = np.where(full, pmid - np.nanmin(np.where(np.isnan(sw), np.inf, sw), axis=1), np.nan)
    valid = full

    sig = {}
    sig["perp_drain"] = np.where(pdr_u>=DRAIN_THR, 1, np.where(pdr_d>=DRAIN_THR, -1, 0))
    sig["spot_drain"] = np.where(sdr_u>=DRAIN_THR, 1, np.where(sdr_d>=DRAIN_THR, -1, 0))
    sig["okx200"] = np.where(okf>=FLOW_THR, 1, np.where(okf<=-FLOW_THR, -1, 0))
    sig["spot_ti"] = np.where(sti>=TI_THR, 1, np.where(sti<=-TI_THR, -1, 0))
    def agree(names, k):
        s = np.zeros(len(bins), dtype="int64")
        for n in names: s += (sig[n]>0).astype("int64") - (sig[n]<0).astype("int64")
        return np.where(s>=k, 1, np.where(s<=-k, -1, 0))
    sig["any2"] = agree(["perp_drain","spot_drain","okx200"], 2)
    sig["all3"] = agree(["perp_drain","spot_drain","okx200"], 3)

    for name, s in sig.items():
        mask = (s != 0) & valid
        # suppressed alert set
        sup = np.zeros(len(bins), dtype=bool); last = -SUPPRESS
        for i in np.where(mask)[0]:
            if i - last >= SUPPRESS: sup[i] = True; last = i
        for jx, thr in enumerate(MOVE_THRS):
            moved = (np.maximum(smax, smin) >= thr) & valid
            prec = float(moved[mask].mean()) if mask.sum() else np.nan
            base = float(moved[valid].mean())
            prec_s = float(moved[sup].mean()) if sup.sum() else np.nan
            results.append({"day":DAY,"signal":name,"thr":thr,"n_alerts":int(mask.sum()),
                "precision":round(prec,4),"base":round(base,4),"lift":round(prec/base,2) if base else np.nan,
                "prec_sup":round(prec_s,4),"n_sup":int(sup.sum())})
        # conditional stats on suppressed alerts (primary events for application)
        if sup.sum():
            ii = np.where(sup)[0]
            A = (sw[ii] - pmid[ii,None]) * s[ii,None]      # dir-aligned forward dev path
            mv = np.nanmax(A, axis=1)                       # move in signal dir (can be <0)
            opp = -np.nanmin(A, axis=1)
            row = {"day":DAY, "dir":s[ii], "mv":mv, "opp":opp}
            half_t = np.full(len(ii), np.nan)
            for r_i in range(len(ii)):
                a = A[r_i]; m = np.nanmax(a)
                if np.isnan(m) or m <= 0: continue
                c = np.argmax(a >= 0.5*m)
                half_t[r_i] = (c+1)*BINW
            row["t_half"] = half_t
            row["s"] = s[ii]
            if name in alert_store:
                alert_store[name].append(row)
    print(f"{DAY} ok {time.time()-t0:.0f}s bins={len(bins)}", flush=True)

R = pd.DataFrame(results)
R.to_csv(f"{OUT}/reverse_signals.csv", index=False)
S = R.groupby(["signal","thr"]).agg(n_alerts=("n_alerts","sum"), precision=("precision","mean"),
    base=("base","mean"), lift=("lift","mean"), prec_sup=("prec_sup","mean"),
    n_sup=("n_sup","sum"), days=("day","nunique")).reset_index()
pd.set_option("display.width", 220)
print(S.to_string(index=False))

# aggregate conditional stats
print("\nconditional stats on suppressed alerts (all days):")
for name, lst in alert_store.items():
    if not lst: continue
    mv = np.concatenate([x["mv"] for x in lst])
    opp = np.concatenate([x["opp"] for x in lst])
    th = np.concatenate([x["t_half"] for x in lst])
    print(f"\n[{name}] n={len(mv)}")
    print(f"  move in signal dir: median={np.nanmedian(mv):+.1f} p25={np.nanpercentile(mv,25):+.1f} p75={np.nanpercentile(mv,75):+.1f} (USD)")
    print(f"  opposite dev      : median={np.nanmedian(opp):+.1f}")
    for thr in MOVE_THRS:
        print(f"  P(move>={thr:g}) = {(mv>=thr).mean():.3f}")
    print(f"  t_half (alert->50% of move): p25={np.nanpercentile(th,25):.2f}s p50={np.nanpercentile(th,50):.2f}s p75={np.nanpercentile(th,75):.2f}s")
np.savez(f"{OUT}/reverse_alerts.npz", **{f"{k}_{f}": np.concatenate([x[f] for x in v]) for k, v in alert_store.items() if v for f in ["mv","opp","t_half","s"]})
print("\nsaved reverse_signals.csv + reverse_alerts.npz")
