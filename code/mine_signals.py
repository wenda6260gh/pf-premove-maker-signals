"""Mine ALL candidate pre-move signals across venues/books/flow. Reverse eval, 14 days."""
import pandas as pd, numpy as np, os, time
from numpy.lib.stride_tricks import sliding_window_view

RAW = os.path.expanduser("~/trading/data/raw")
OUT = os.path.expanduser("~/trading/research/premove")
BINW = 0.1; W = 20; SUPPRESS = 50
DAYS = [f"2026{d}" for d in range(1123, 1131)] + [f"202612{dd:02d}" for dd in range(1, 8)]
SPOT_SHIFT = 0.050
THRS = [12.0, 20.0]

rows = []
store = {}

for DAY in DAYS:
    t0 = time.time()
    try:
        perp = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_perp_{DAY}.parquet", columns=["ts","mid","spread","obi_l1","obi_l5","bid1_qty","ask1_qty","bid2_qty","ask2_qty","bid3_qty","ask3_qty"])
        spot = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_spot_{DAY}.parquet", columns=["ts","mid","bid1_qty","ask1_qty"])
        okxb = pd.read_parquet(f"{RAW}/perp/OKX_BTC-USDT-SWAP_{DAY}.parquet", columns=["ts","mid"])
        okxt = pd.read_parquet(f"{RAW}/perp/OKX_BTC-USDT-SWAP_trades_{DAY}.parquet", columns=["ts","sz","side"])
        pft  = pd.read_parquet(f"{RAW}/updown/btc5m_trades_{DAY}.parquet", columns=["ts","token","side","size"])
    except Exception:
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
    pft["ts"] = pft.ts + 0.550
    tmin = max(perp.ts.min(), spot.ts.min(), okxb.ts.min(), okxt.ts.min(), pft.ts.min()) + 65
    tmax = min(perp.ts.max(), spot.ts.max(), okxb.ts.max(), okxt.ts.max(), pft.ts.max()) - 5
    bins = np.arange(np.ceil(tmin/BINW), np.floor(tmax/BINW)).astype("int64")
    bt = bins*BINW
    n = len(bins)
    def gl(t, v):
        idx = np.searchsorted(t, bt+BINW, side="right")-1
        out = np.full(n, np.nan); m = idx>=0
        out[m] = v[idx[m]]; return out
    pmid = gl(perp.ts.values, perp.mid.values)
    pspr = gl(perp.ts.values, perp.spread.values)
    pob1 = gl(perp.ts.values, perp.obi_l1.values)
    pob5 = gl(perp.ts.values, perp.obi_l5.values)
    pb1 = gl(perp.ts.values, perp.bid1_qty.values); pa1 = gl(perp.ts.values, perp.ask1_qty.values)
    pb2 = gl(perp.ts.values, perp.bid2_qty.values); pa2 = gl(perp.ts.values, perp.ask2_qty.values)
    pb3 = gl(perp.ts.values, perp.bid3_qty.values); pa3 = gl(perp.ts.values, perp.ask3_qty.values)
    smid = gl(spot.ts.values, spot.mid.values)
    sb1 = gl(spot.ts.values, spot.bid1_qty.values); sa1 = gl(spot.ts.values, spot.ask1_qty.values)
    kmid = gl(okxb.ts.values, okxb.mid.values)
    # okx trades
    okt = okxt.ts.values; oksz = okxt.sz.values
    okbuy = np.where(okxt.side=="buy", oksz, 0.0); oksell = np.where(okxt.side=="sell", oksz, 0.0)
    posE = np.searchsorted(okt, bt+BINW, side="right")
    def roll(cb, w):
        return cb[np.clip(posE,0,len(cb)-1)] - cb[np.clip(posE-w,0,len(cb)-1)]
    cbuy = np.concatenate([[0.0], np.cumsum(okbuy)]); csell = np.concatenate([[0.0], np.cumsum(oksell)])
    cbuyd = np.concatenate([[0.0], np.cumsum(okbuy-oksell)])
    net2s = roll(cbuyd, 20); net5s = roll(cbuyd, 50); net10s = roll(cbuyd, 100); net30s = roll(cbuyd, 300)
    buy10 = roll(cbuy, 100); sell10 = roll(csell, 100)
    tot10 = buy10 + sell10
    cnt5 = np.diff(np.concatenate([[0.0], np.cumsum(np.bincount(np.clip(np.searchsorted(okt, bt+BINW, side="right")-1, 0, n-1), minlength=n))]))
    cnt5s = np.concatenate([[0.0], np.cumsum(np.bincount(np.clip(np.searchsorted(okt, bt+BINW, side="right")-1, 0, n-1), minlength=n))])
    cnt5s = cnt5s[np.clip(posE,0,n)] - cnt5s[np.clip(posE-50,0,n)]
    # PF flow: up-pressure = buy Up + sell Down (+1); sell Up + buy Down (-1)
    pft_sgn = np.where(pft.side=="BUY", 1.0, -1.0) * np.where(pft.token=="up", 1.0, -1.0)
    pft_t = pft.ts.values
    cbp = np.concatenate([[0.0], np.cumsum(pft["size"].values*pft_sgn)])
    posP = np.searchsorted(pft_t, bt+BINW, side="right")
    pfnet10 = cbp[np.clip(posP,0,len(cbp)-1)] - cbp[np.clip(posP-100,0,len(cbp)-1)]
    pfnet5  = cbp[np.clip(posP,0,len(cbp)-1)] - cbp[np.clip(posP-50,0,len(cbp)-1)]
    # big prints (okx >=100 BTC in 10s) sign=side
    big = np.where(oksz >= 100)[0]
    bigsig = np.zeros(n, "int64"); bigsz = np.zeros(n)
    for bi in big:
        b0 = np.searchsorted(bt, okt[bi]); b1 = np.searchsorted(bt, okt[bi]+10)
        for j in range(b0, min(b1, n)):
            if oksz[bi] > bigsz[j]:
                bigsz[j] = oksz[bi]; bigsig[j] = 1 if okxt.side.values[bi]=="buy" else -1
    bigsig = np.where(bigsz >= 100, bigsig, 0)
    # PF big trades >=400 shares
    pfbig = np.where(pft["size"].values >= 400)[0]
    pfbsig = np.zeros(n, "int64"); pfbsz = np.zeros(n)
    pfsz = pft["size"].values
    for bi in pfbig:
        b0 = np.searchsorted(bt, pft_t[bi]); b1 = np.searchsorted(bt, pft_t[bi]+10)
        for j in range(b0, min(b1, n)):
            if pfsz[bi] > pfbsz[j]:
                pfbsz[j] = pfsz[bi]; pfbsig[j] = 1 if pft_sgn[bi] > 0 else -1
    pfbsig = np.where(pfbsz >= 400, pfbsig, 0)
    # quiet regime
    ext = np.concatenate([pmid, np.full(600, np.nan)])
    rv60 = np.nanstd(np.where(np.isnan(np.diff(sliding_window_view(ext,600)[:n],axis=1)),0,np.diff(sliding_window_view(ext,600)[:n],axis=1)),axis=1)
    quiet = rv60 < np.nanmedian(rv60)
    # forward move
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
    sdr_u, sdr_d = drain(sa1), drain(sb1)
    a3 = pa1+pa2+pa3; b3 = pb1+pb2+pb3
    a3d_u, a3d_d = drain(a3), drain(b3)
    # microprice: (ask*bid_sz + bid*ask_sz)/(bid+ask) - mid ; reconstruct px from mid/spread
    spr = np.where(np.isnan(pspr), 0.1, pspr)
    bidpx = pmid - spr/2; askpx = pmid + spr/2
    btot = np.where(pb1+pa1>0, pb1+pa1, np.nan)
    micro = (askpx*pb1 + bidpx*pa1) / btot - pmid
    # wall pull L2+L3
    wa = pa2+pa3; wb = pb2+pb3
    def drop(q):
        base = np.roll(q, W); base[:W] = np.nan
        return base - q
    da, db = drop(wa), drop(wb)
    # basis
    basis = pmid - smid
    bs_med = pd.Series(basis).rolling(6000, min_periods=600).median().to_numpy()
    bs_dev = basis - bs_med
    # leads
    d2_spot = smid - np.roll(smid, 2); d2_perp = pmid - np.roll(pmid, 2)
    d2_okx = kmid - np.roll(kmid, 2)
    d2_spot[:2] = np.nan; d2_perp[:2] = np.nan; d2_okx[:2] = np.nan
    # pf obi via active slot
    slot_starts = np.arange(np.floor(bt[0]/300)*300, bt[-1]+300, 300)
    pfobi = np.full(n, np.nan)

    SIG = {}
    SIG["p_obi30"] = np.where(pob1>=0.30,1,np.where(pob1<=-0.30,-1,0))
    SIG["p_obi50"] = np.where(pob1>=0.50,1,np.where(pob1<=-0.50,-1,0))
    SIG["p_obi5_30"] = np.where(pob5>=0.30,1,np.where(pob5<=-0.30,-1,0))
    SIG["p_micro1"] = np.where(micro>=1.0,1,np.where(micro<=-1.0,-1,0))
    SIG["p_micro25s"] = np.where(micro>=np.maximum(0.25*spr,0.3),1,np.where(micro<=-np.maximum(0.25*spr,0.3),-1,0))
    SIG["p_l3ratio"] = np.where(np.log(np.where(b3>0,b3,np.nan)/np.where(a3>0,a3,np.nan))>=0.4,1,
                                np.where(np.log(np.where(a3>0,a3,np.nan)/np.where(b3>0,b3,np.nan))>=0.4,-1,0))
    SIG["p_drain20"] = np.where(pdr_u>=0.20,1,np.where(pdr_d>=0.20,-1,0))
    SIG["p_drain30"] = np.where(pdr_u>=0.30,1,np.where(pdr_d>=0.30,-1,0))
    SIG["p_l3drain20"] = np.where(a3d_u>=0.20,1,np.where(a3d_d>=0.20,-1,0))
    SIG["p_wallpull"] = np.where((da>=0.4*np.maximum(np.roll(wa,W),1))&(wa>50),1,
                                 np.where((db>=0.4*np.maximum(np.roll(wb,W),1))&(wb>50),-1,0))
    SIG["p_obiflip"] = np.where((pob1>=0.2)&(np.roll(pob1,W)<=-0.2),1,
                                np.where((pob1<=-0.2)&(np.roll(pob1,W)>=0.2),-1,0))
    SIG["o_flow2s500"] = np.where(net2s>=500,1,np.where(net2s<=-500,-1,0))
    SIG["o_flow5s300"] = np.where(net5s>=300,1,np.where(net5s<=-300,-1,0))
    SIG["o_flow10s500"] = np.where(net10s>=500,1,np.where(net10s<=-500,-1,0))
    SIG["o_bigprint"] = bigsig
    SIG["o_ratio10"] = np.where((buy10/np.where(tot10>0,tot10,np.nan)>=0.70)&(tot10>=200),1,
                                np.where((sell10/np.where(tot10>0,tot10,np.nan)>=0.70)&(tot10>=200),-1,0))
    vpin = np.abs(net30s)/np.where((roll(cbuy,300)+roll(csell,300))>0,(roll(cbuy,300)+roll(csell,300)),np.nan)
    SIG["o_vpin30"] = np.where((vpin>=0.5)&(roll(cbuy,300)+roll(csell,300)>=300), np.where(net30s>0,1,-1), 0)
    SIG["o_cnt5s"] = np.where(cnt5s>=np.nanquantile(cnt5s,0.995), np.where(net5s>=0,1,-1), 0)
    SIG["o_accel"] = np.where((net2s>=150)&(net2s-np.roll(net2s,20)>=150),1,
                              np.where((net2s<=-150)&(net2s-np.roll(net2s,20)<=-150),-1,0))
    SIG["x_basis"] = np.where(bs_dev>=8,-1,np.where(bs_dev<=-8,1,0))
    SIG["x_spotlead"] = np.where((d2_spot>=3)&(np.abs(d2_perp)<=1),1,
                                 np.where((d2_spot<=-3)&(np.abs(d2_perp)<=1),-1,0))
    SIG["x_okxlead"] = np.where((d2_okx>=3)&(np.abs(d2_perp)<=1),1,
                                np.where((d2_okx<=-3)&(np.abs(d2_perp)<=1),-1,0))
    SIG["x_okxperp"] = np.where((kmid-pmid)>=5,1,np.where((kmid-pmid)<=-5,-1,0))
    SIG["pf_flow10s"] = np.where(pfnet10>=150,1,np.where(pfnet10<=-150,-1,0))
    SIG["pf_flow5s"] = np.where(pfnet5>=100,1,np.where(pfnet5<=-100,-1,0))
    SIG["pf_bigtrade"] = pfbsig
    SIG["p_spread_wide"] = np.where(pspr>=2*np.nanmedian(pspr), np.where(pob1>=0,1,-1), 0)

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
            # per-day lift for consistency
            r["lift12"] = (r["prec_12"]/r["base_12"]) if r["base_12"] else np.nan
            rows.append(r)
            if regime=="quiet" and name not in store and len(ii):
                store[name] = {"mv":[], "s":[]}
            if regime=="quiet" and len(ii):
                store.setdefault(name, {"mv":[], "s":[]})
                store[name]["mv"].append(mv); store[name]["s"].append(s[ii])
    print(f"{DAY} ok {time.time()-t0:.0f}s sigs={len(SIG)}", flush=True)

R = pd.DataFrame(rows)
R.to_csv(f"{OUT}/mine_all.csv", index=False)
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
pd.set_option("display.width", 240)
print("\n===== QUIET REGIME (base12=1.5%, base20=0.20%) =====")
print(S[S.regime=="quiet"][["sig","alerts_day","prec12","lift12","prec20","lift20","med_mv","lift12_min","days"]].to_string(index=False))
print("\n===== ALL REGIME (base12=11.4%, base20=3.8%) =====")
print(S[S.regime=="all"][["sig","alerts_day","prec12","lift12","prec20","lift20","med_mv","lift12_min","days"]].to_string(index=False))
np.savez(f"{OUT}/mine_alerts.npz", **{f"{k}_{f}": np.concatenate(v[f]) for k,v in store.items() if v.get("mv") for f in ["mv","s"]})
print("\nsaved mine_all.csv + mine_alerts.npz")
