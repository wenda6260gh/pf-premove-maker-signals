"""Extra pre-move signals: Hawkes trade intensity, OBI variants, time-of-day. 14 days, same framework as mine_signals.py.
Also evaluates REVERSED (faded) sign for every new signal."""
import pandas as pd, numpy as np, os, time
from numpy.lib.stride_tricks import sliding_window_view

RAW = os.path.expanduser("~/trading/data/raw")
OUT = os.path.expanduser("~/trading/research/premove")
BINW = 0.1; W = 20; SUPPRESS = 50
DAYS = [f"2026{d}" for d in range(1123, 1131)] + [f"202612{dd:02d}" for dd in range(1, 8)]
SPOT_SHIFT = 0.050
THRS = [12.0, 20.0]

rows = []      # signal eval, same schema as mine_all
hrows = []     # by-hour precision for select signals

# reference stars recomputed so hour-split is on identical masks/features
H_SIGS = ["sprx3", "micro_1$", "drain30", "obiflip", "okx2s500"]

for DAY in DAYS:
    t0 = time.time()
    try:
        perp = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_perp_{DAY}.parquet", columns=["ts","mid","spread","obi_l1","bid1_qty","ask1_qty"])
        spot = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_spot_{DAY}.parquet", columns=["ts","mid","bid1_qty","ask1_qty"])
        okxb = pd.read_parquet(f"{RAW}/perp/OKX_BTC-USDT-SWAP_{DAY}.parquet", columns=["ts","mid","obi_l1","ti_30s"])
        okxt = pd.read_parquet(f"{RAW}/perp/OKX_BTC-USDT-SWAP_trades_{DAY}.parquet", columns=["ts","sz","side"])
        pfo  = pd.read_parquet(f"{RAW}/updown/btc5m_obi_{DAY}.parquet", columns=["ts","obi_up_l1"])
        pft  = pd.read_parquet(f"{RAW}/updown/btc5m_trades_{DAY}.parquet", columns=["ts","token","side","size","ti_300s"])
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
    spot["ts"] = spot.ts + SPOT_SHIFT
    pfo["ts"] = pfo.ts + 0.550
    pft["ts"] = pft.ts + 0.550
    tmin = max(perp.ts.min(), spot.ts.min(), okxb.ts.min(), okxt.ts.min(), pft.ts.min(), pfo.ts.min()) + 65
    tmax = min(perp.ts.max(), spot.ts.max(), okxb.ts.max(), okxt.ts.max(), pft.ts.max(), pfo.ts.max()) - 5
    bins = np.arange(np.ceil(tmin/BINW), np.floor(tmax/BINW)).astype("int64")
    bt = bins*BINW
    n = len(bins)
    hour = ((bt//3600) % 24).astype(int)
    def gl(t, v):
        idx = np.searchsorted(t, bt+BINW, side="right")-1
        out = np.full(n, np.nan); m = idx>=0
        out[m] = v[idx[m]]; return out
    pmid = gl(perp.ts.values, perp.mid.values)
    pspr = gl(perp.ts.values, perp.spread.values)
    pob1 = gl(perp.ts.values, perp.obi_l1.values)
    pb1 = gl(perp.ts.values, perp.bid1_qty.values); pa1 = gl(perp.ts.values, perp.ask1_qty.values)
    sb1 = gl(spot.ts.values, spot.bid1_qty.values); sa1 = gl(spot.ts.values, spot.ask1_qty.values)
    kob1 = gl(okxb.ts.values, okxb.obi_l1.values)
    kti  = gl(okxb.ts.values, okxb.ti_30s.values)
    pfob = gl(pfo.ts.values, pfo.obi_up_l1.values)
    # okx trades
    okt = okxt.ts.values
    okbuy = np.where(okxt.side=="buy", okxt.sz.values, 0.0); oksell = np.where(okxt.side=="sell", okxt.sz.values, 0.0)
    j = np.clip(np.searchsorted(bt, okt, side="right")-1, 0, n-1)
    buyb = np.bincount(j, weights=okbuy, minlength=n)
    sellb = np.bincount(j, weights=oksell, minlength=n)
    cbuyd = np.concatenate([[0.0], np.cumsum(okbuy-oksell)])
    posE = np.searchsorted(okt, bt+BINW, side="right")
    net2s = cbuyd[np.clip(posE,0,len(cbuyd)-1)] - cbuyd[np.clip(posE-20,0,len(cbuyd)-1)]
    # Hawkes (exp kernel via ewm): lam_t = a*x_t + (1-a)*lam_{t-1}, a=1-exp(-BINW/tau)
    def hawkes(x, tau):
        a = 1-np.exp(-BINW/tau)
        return pd.Series(x).ewm(alpha=a, adjust=False).mean().to_numpy()
    lam_b2, lam_s2 = hawkes(buyb, 2.0), hawkes(sellb, 2.0)
    lam_b10, lam_s10 = hawkes(buyb, 10.0), hawkes(sellb, 10.0)
    dl2 = lam_b2 - lam_s2
    dl10 = lam_b10 - lam_s10
    tot5 = lam_b2 + lam_s2  # burst measure (tau 2s both sides)
    acc2 = dl2 - np.roll(dl2, 20); acc2[:20] = np.nan
    # PF signed flow hawkes (up-pressure + / down-pressure -)
    pft_sgn = np.where(pft.side=="BUY", 1.0, -1.0) * np.where(pft.token=="up", 1.0, -1.0)
    jp = np.clip(np.searchsorted(bt, pft.ts.values, side="right")-1, 0, n-1)
    pfw = np.bincount(jp, weights=pft["size"].values*pft_sgn, minlength=n)
    pfl5 = hawkes(pfw, 5.0)
    pfti = gl(pft.ts.values, pft["ti_300s"].values)
    # quiet regime & forward move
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
    sobi = (sb1-sa1)/np.where(sb1+sa1>0, sb1+sa1, np.nan)

    SIG = {}
    # ---- reference stars (identical definitions to top_signals.py) ----
    SIG["sprx3"] = np.where(pspr>=3*sprmed, np.where(pob1>=0,1,-1), 0)
    SIG["micro_1$"] = np.where(micro>=1.0,1,np.where(micro<=-1.0,-1,0))
    SIG["drain30"] = np.where(pdr_u>=0.30,1,np.where(pdr_d>=0.30,-1,0))
    SIG["obiflip"] = np.where((pob1>=0.2)&(np.roll(pob1,W)<=-0.2),1,
                              np.where((pob1<=-0.2)&(np.roll(pob1,W)>=0.2),-1,0))
    SIG["okx2s500"] = np.where(net2s>=500,1,np.where(net2s<=-500,-1,0))
    # ---- Hawkes ----
    def q(x, p): return np.nanquantile(x, p)
    SIG["hk_imb2"] = np.where(dl2>=q(dl2,0.995),1,np.where(dl2<=q(dl2,0.005),-1,0))
    SIG["hk_imb10"] = np.where(dl10>=q(dl10,0.995),1,np.where(dl10<=q(dl10,0.005),-1,0))
    SIG["hk_burst"] = np.where(tot5>=q(tot5,0.995), np.where(dl2>=0,1,-1), 0)
    SIG["hk_accel"] = np.where(acc2>=q(acc2,0.995),1,np.where(acc2<=q(acc2,0.005),-1,0))
    SIG["hk_pf5"] = np.where(pfl5>=q(pfl5,0.995),1,np.where(pfl5<=q(pfl5,0.005),-1,0))
    # ---- OBI ----
    SIG["s_obi30"] = np.where(sobi>=0.30,1,np.where(sobi<=-0.30,-1,0))
    SIG["s_obi50"] = np.where(sobi>=0.50,1,np.where(sobi<=-0.50,-1,0))
    SIG["k_obi30"] = np.where(kob1>=0.30,1,np.where(kob1<=-0.30,-1,0))
    SIG["k_obiflip"] = np.where((kob1>=0.2)&(np.roll(kob1,W)<=-0.2),1,
                                np.where((kob1<=-0.2)&(np.roll(kob1,W)>=0.2),-1,0))
    SIG["pf_obi30"] = np.where(pfob>=0.30,1,np.where(pfob<=-0.30,-1,0))
    SIG["p_obimom"] = np.where(pob1-np.roll(pob1,W)>=0.4,1,np.where(pob1-np.roll(pob1,W)<=-0.4,-1,0))
    SIG["k_ti30"] = np.where(kti>=np.nanquantile(kti,0.99),1,np.where(kti<=np.nanquantile(kti,0.01),-1,0))
    SIG["pf_ti300"] = np.where(pfti>=np.nanquantile(pfti,0.99),1,np.where(pfti<=np.nanquantile(pfti,0.01),-1,0))
    # ---- reversed variants of everything new ----
    NEWS = [k for k in SIG if k not in ("sprx3","micro_1$","drain30","obiflip","okx2s500")]
    for k in NEWS:
        SIG[k+"_rev"] = (-SIG[k]).astype(int)

    for name, s in SIG.items():
        for regime, regm in [("all", np.ones(n,bool)), ("quiet", quiet)]:
            mask = (s != 0) & valid & regm
            sup = np.zeros(n, bool); last = -SUPPRESS
            for i in np.where(mask)[0]:
                if i - last >= SUPPRESS: sup[i] = True; last = i
            ii = np.where(sup)[0]
            A = (sw[ii] - pmid[ii,None]) * s[ii,None]
            mv = np.nanmax(A, axis=1)
            r = {"day":DAY,"sig":name,"regime":regime,"n_sup":int(sup.sum())}
            for thr in THRS:
                r[f"prec_{thr:g}"] = float((mv>=thr).mean()) if len(ii) else np.nan
                r[f"base_{thr:g}"] = float(((np.maximum(smax,smin)>=thr)&valid&regm).mean())
            r["med_mv"] = float(np.nanmedian(mv)) if len(ii) else np.nan
            r["lift12"] = (r["prec_12"]/r["base_12"]) if r["base_12"] else np.nan
            rows.append(r)
        # by-hour in quiet regime (all sigs incl. references)
        if True:
            mask = (s != 0) & valid & quiet
            sup = np.zeros(n, bool); last = -SUPPRESS
            for i in np.where(mask)[0]:
                if i - last >= SUPPRESS: sup[i] = True; last = i
            ii = np.where(sup)[0]
            A = (sw[ii] - pmid[ii,None]) * s[ii,None]
            mv = np.nanmax(A, axis=1)
            b12 = (np.maximum(smax,smin)>=12)&valid&quiet
            b20 = (np.maximum(smax,smin)>=20)&valid&quiet
            for h in range(24):
                mh = hour[ii]==h
                if mh.sum() < 5: continue
                hrows.append({"day":DAY,"sig":name,"hour":h,"n":int(mh.sum()),
                    "prec12": float((mv[mh]>=12).mean()),
                    "prec20": float((mv[mh]>=20).mean()),
                    "base12": float(b12[hour==h].mean()),
                    "base20": float(b20[hour==h].mean())})
    print(f"{DAY} ok {time.time()-t0:.0f}s sigs={len(SIG)}", flush=True)

R = pd.DataFrame(rows)
R.to_csv(f"{OUT}/extra_all.csv", index=False)
H = pd.DataFrame(hrows)
H.to_csv(f"{OUT}/extra_by_hour.csv", index=False)

S = R.groupby(["sig","regime"]).agg(n=("n_sup","sum"),
    prec12=("prec_12","mean"), base12=("base_12","mean"),
    prec20=("prec_20","mean"), base20=("base_20","mean"),
    med_mv=("med_mv","mean"),
    lift12_min=("lift12","min"), lift12_med=("lift12","median"),
    days=("day","nunique")).reset_index()
S["alerts_day"] = (S["n"]/S["days"]).round(0)
S["lift12"] = (S["prec12"]/S["base12"]).round(2)
S["lift20"] = (S["prec20"]/S["base20"]).round(2)
S = S.sort_values(["regime","lift20"], ascending=[True,False])
pd.set_option("display.width", 260)
cols = ["sig","alerts_day","prec12","lift12","prec20","lift20","med_mv","lift12_min","days"]
print("\n===== QUIET REGIME (base12~1.5%, base20~0.20%) =====")
print(S[S.regime=="quiet"][cols].to_string(index=False))
print("\n===== ALL REGIME (base12~11.4%, base20~3.8%) =====")
print(S[S.regime=="all"][cols].to_string(index=False))

# ---- time-of-day summary: per-hour precision for key signals (quiet, n>=200 total) ----
print("\n===== TIME-OF-DAY: quiet-regime prec12 by UTC hour =====")
tot = H.groupby(["sig","hour"]).agg(n=("n","sum"), prec12=("prec12","mean"), prec20=("prec20","mean"), base12=("base12","mean")).reset_index()
piv = tot[tot.n>=200].pivot_table(index="sig", columns="hour", values="prec12")
piv = piv.reindex([s for s in S[S.regime=="quiet"].sig if s in piv.index])
print((piv*100).round(1).to_string())
print("\n===== TIME-OF-DAY: base12 by UTC hour (quiet) =====")
pb = tot.groupby("hour")[["base12","base20"]].mean()
print((pb*100).round(2).to_string())
print("\nsaved extra_all.csv + extra_by_hour.csv")
