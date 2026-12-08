"""Reverse direction: P(move | signal) over 100ms grid, all clean days 11/23-12/7.

Signals (trailing 2s at t, direction = pressure side):
  S1 perp L1 drain>=10% (ask side=up, bid side=down)
  S2 spot L1 drain>=10%
  S3 OKX net taker flow >= 200 BTC (2s)  [also >=50 variant]
  S4 spot ti30 >= 0.15
  S5 >=2 of {S1,S2,S3} agree in sign
  S6 all 3 agree
Forward move: max |mid[t+1..t+20] - mid[t]| over next 2s (perp mid, 100ms grid).
Alert suppression: 5s after each alert (budget view). Days: perp coverage filter.
"""
import pandas as pd, numpy as np, os, sys, json, time

RAW = os.path.expanduser("~/trading/data/raw")
OUT = os.path.expanduser("~/trading/research/premove")
os.makedirs(OUT, exist_ok=True)
BINW = 0.1
DAYS = [f"2026{d}" for d in range(1123, 1131)] + [f"202612{dd:02d}" for dd in range(1, 8)]
SPOT_SHIFT = 0.050   # s
DRAIN_THR = 0.10
FLOW_THR = 200.0
FLOW_THR2 = 50.0
TI_THR = 0.15
MOVE_THRS = [8.0, 12.0, 20.0]
SUPPRESS = 50  # bins (5s)

results = []
details = []
for DAY in DAYS:
    t0 = time.time()
    try:
        perp = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_perp_{DAY}.parquet",
                               columns=["ts","mid","bid1_qty","ask1_qty"])
        spot = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_spot_{DAY}.parquet",
                               columns=["ts","mid","bid1_qty","ask1_qty","ti_30s"])
        okx = pd.read_parquet(f"{RAW}/perp/OKX_BTC-USDT-SWAP_trades_{DAY}.parquet", columns=["ts","sz","side"])
    except Exception as e:
        print(f"{DAY}: load fail {e}"); continue
    # hour coverage filter: keep hours with >=90% 200ms-bin perp coverage
    t = perp.ts.values
    keep = np.zeros(len(t), dtype=bool)
    T0D = np.floor(t.min()/3600)*3600
    for h in range(24):
        m = (t >= T0D+h*3600) & (t < T0D+(h+1)*3600)
        if m.sum() < 100: continue
        th = t[m]
        cov = len(np.unique(np.floor(th/0.2)))/18000
        if cov >= 0.90:
            keep |= m
    perp = perp[keep]
    if len(perp) < 1_000_000:
        print(f"{DAY}: insufficient clean perp data"); continue
    spot["ts"] = spot.ts + SPOT_SHIFT
    tmin = max(perp.ts.min(), spot.ts.min(), okx.ts.min()) + 5
    tmax = min(perp.ts.max(), spot.ts.max(), okx.ts.max()) - 5
    bins = np.arange(np.ceil(tmin/BINW), np.floor(tmax/BINW)).astype("int64")
    bt = bins*BINW

    def grid_last(t, v):
        idx = np.searchsorted(t, bt+BINW, side="right")-1
        out = np.full(len(bins), np.nan); m = idx>=0
        out[m] = v[idx[m]]; return out

    pmid = grid_last(perp.ts.values, perp.mid.values)
    pbq  = grid_last(perp.ts.values, perp.bid1_qty.values)
    paq  = grid_last(perp.ts.values, perp.ask1_qty.values)
    smid = grid_last(spot.ts.values, spot.mid.values)
    sbq  = grid_last(spot.ts.values, spot.bid1_qty.values)
    saq  = grid_last(spot.ts.values, spot.ask1_qty.values)
    sti  = grid_last(spot.ts.values, spot.ti_30s.values)
    okt  = okx.ts.values
    oksgn = np.where(okx.side=="buy", 1.0, -1.0)
    okcs = np.concatenate([[0.0], np.cumsum(okx.sz.to_numpy()*oksgn)])
    pos = np.searchsorted(okt, bt+BINW, side="right")
    okflow2s = okcs[np.clip(pos, 0, len(okcs)-1)] - okcs[np.clip(pos-20, 0, len(okcs)-1)]

    W = 20
    def drain(q):
        base = np.roll(q, W); base[:W] = np.nan
        return (base - q) / np.where(base > 0, base, np.nan)
    pdr_up, pdr_dn = drain(paq), drain(pbq)
    sdr_up, sdr_dn = drain(saq), drain(sbq)

    W = 20
    # forward segment stats vectorized: windows [i+1, i+W]
    from numpy.lib.stride_tricks import sliding_window_view
    ext = np.concatenate([pmid, np.full(W, np.nan)])
    sw = sliding_window_view(ext, W)[:len(bins)]          # [i, i+W)
    seg = sw[:, 1:]                                       # [i+1, i+W]
    full = ~np.isnan(seg).any(axis=1) & ~np.isnan(pmid)
    seg_max = np.where(full, np.nanmax(np.where(np.isnan(seg), -np.inf, seg), axis=1) - pmid, np.nan)
    seg_min = np.where(full, pmid - np.nanmin(np.where(np.isnan(seg), np.inf, seg), axis=1), np.nan)
    valid = full

    sig = {}
    sig["perp_drain"] = np.where(pdr_up>=DRAIN_THR, 1, np.where(pdr_dn>=DRAIN_THR, -1, 0))
    sig["spot_drain"] = np.where(sdr_up>=DRAIN_THR, 1, np.where(sdr_dn>=DRAIN_THR, -1, 0))
    sig["okx200"] = np.where(okflow2s>=FLOW_THR, 1, np.where(okflow2s<=-FLOW_THR, -1, 0))
    sig["okx50"]  = np.where(okflow2s>=FLOW_THR2, 1, np.where(okflow2s<=-FLOW_THR2, -1, 0))
    sig["spot_ti"] = np.where(sti>=TI_THR, 1, np.where(sti<=-TI_THR, -1, 0))
    def agree(names, k):
        s = np.zeros(len(bins), dtype="int64")
        for n in names: s += (sig[n] > 0).astype("int64") - (sig[n] < 0).astype("int64")
        return np.where(s>=k, 1, np.where(s<=-k, -1, 0))
    sig["any2"] = agree(["perp_drain","spot_drain","okx200"], 2)
    sig["all3"] = agree(["perp_drain","spot_drain","okx200"], 3)

    for name, s in sig.items():
        for j, thr in enumerate(MOVE_THRS):
            moved = (np.maximum(seg_max, seg_min) >= thr) & valid
            correct = moved & (((s>0)&(seg_max>=seg_min)) | ((s<0)&(seg_min>seg_max)))
            total = moved & (((s!=0)))  # any signal
            mask = (s != 0) & valid
            n_alert = int(mask.sum())
            base_rate = float(moved[valid].mean())
            prec = float(moved[mask].mean()) if n_alert else np.nan
            dir_acc = float(correct[mask].mean()) if n_alert else np.nan
            # suppressed (5s) view
            sup_mask = np.zeros(len(bins), dtype=bool)
            last = -SUPPRESS
            for i in np.where(mask)[0]:
                if i - last >= SUPPRESS:
                    sup_mask[i] = True; last = i
            n_sup = int(sup_mask.sum())
            prec_sup = float(moved[sup_mask].mean()) if n_sup else np.nan
            dir_sup = float(correct[sup_mask].mean()) if n_sup else np.nan
            results.append({"day": DAY, "signal": name, "move_thr": thr, "n_alerts": n_alert,
                            "precision": round(prec,4), "base": round(base_rate,4),
                            "dir_acc": round(dir_acc,4), "n_sup": n_sup,
                            "prec_sup": round(prec_sup,4), "dir_sup": round(dir_sup,4)})
    print(f"{DAY}: done {time.time()-t0:.0f}s bins={len(bins)} alerts perp_drain={int((sig['perp_drain']!=0).sum())}", flush=True)

R = pd.DataFrame(results)
R.to_csv(f"{OUT}/reverse_signals.csv", index=False)
S = R.groupby(["signal","move_thr"]).agg(n_alerts=("n_alerts","sum"), precision=("precision","mean"),
    base=("base","mean"), dir_acc=("dir_acc","mean"), n_sup=("n_sup","sum"),
    prec_sup=("prec_sup","mean"), dir_sup=("dir_sup","mean"), days=("day","nunique")).reset_index()
pd.set_option("display.width", 200)
print(S.to_string(index=False))
