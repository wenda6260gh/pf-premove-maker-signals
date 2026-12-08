"""Extra round 2: momentum/reversal, perp-spot OBI diff z, OKX obi_l5, RV-hot any-dir, t-into-slot analysis.
Covers queue-race report 3.5 inventory gaps: BN r1/5/10 (ridge taker features), perp-spot OBI z, obi5 depth (OKX-valid)."""
import pandas as pd, numpy as np, os, time
from numpy.lib.stride_tricks import sliding_window_view

RAW = os.path.expanduser("~/trading/data/raw")
OUT = os.path.expanduser("~/trading/research/premove")
BINW = 0.1; W = 20; SUPPRESS = 50
DAYS = [f"2026{d}" for d in range(1123, 1131)] + [f"202612{dd:02d}" for dd in range(1, 8)]
SPOT_SHIFT = 0.050
THRS = [12.0, 20.0]
rows = []    # signed/anydir signal eval
trows = []   # by t-into-slot (60s buckets)

for DAY in DAYS:
    t0 = time.time()
    try:
        perp = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_perp_{DAY}.parquet", columns=["ts","mid","spread","obi_l1","bid1_qty","ask1_qty"])
        spot = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_spot_{DAY}.parquet", columns=["ts","mid","bid1_qty","ask1_qty"])
        okxb = pd.read_parquet(f"{RAW}/perp/OKX_BTC-USDT-SWAP_{DAY}.parquet", columns=["ts","mid","obi_l5"])
        okxt = pd.read_parquet(f"{RAW}/perp/OKX_BTC-USDT-SWAP_trades_{DAY}.parquet", columns=["ts","sz","side"])
        pfo  = pd.read_parquet(f"{RAW}/updown/btc5m_obi_{DAY}.parquet", columns=["ts","obi_up_l1","slug"])
    except Exception as e:
        print(f"{DAY}: load fail {e}"); continue
    # slot alignment check (once): slug epoch must be multiple of 300
    ss = int(str(pfo.slug.iloc[0]).rsplit("-",1)[1])
    if ss % 300 != 0: print(f"{DAY}: WARNING slot start {ss} not 300-aligned")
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
    tmin = max(perp.ts.min(), spot.ts.min(), okxb.ts.min(), okxt.ts.min(), pfo.ts.min()) + 65
    tmax = min(perp.ts.max(), spot.ts.max(), okxb.ts.max(), okxt.ts.max(), pfo.ts.max()) - 5
    bins = np.arange(np.ceil(tmin/BINW), np.floor(tmax/BINW)).astype("int64")
    bt = bins*BINW; n = len(bins)
    tslot = (bt % 300).astype(int)
    tbucket = tslot//60
    def gl(t, v):
        idx = np.searchsorted(t, bt+BINW, side="right")-1
        out = np.full(n, np.nan); m = idx>=0
        out[m] = v[idx[m]]; return out
    pmid = gl(perp.ts.values, perp.mid.values)
    pspr = gl(perp.ts.values, perp.spread.values)
    pob1 = gl(perp.ts.values, perp.obi_l1.values)
    pb1 = gl(perp.ts.values, perp.bid1_qty.values); pa1 = gl(perp.ts.values, perp.ask1_qty.values)
    smid = gl(spot.ts.values, spot.mid.values)
    sb1 = gl(spot.ts.values, spot.bid1_qty.values); sa1 = gl(spot.ts.values, spot.ask1_qty.values)
    kob5 = gl(okxb.ts.values, okxb.obi_l5.values)
    # okx hawkes burst (for t-slot table)
    okt = okxt.ts.values
    totw = np.where(okxt.side=="buy", okxt.sz.values, 0.0) + np.where(okxt.side=="sell", okxt.sz.values, 0.0)
    j = np.clip(np.searchsorted(bt, okt, side="right")-1, 0, n-1)
    totb = np.bincount(j, weights=totw, minlength=n)
    a2 = 1-np.exp(-BINW/2.0)
    tot5 = pd.Series(totb).ewm(alpha=a2, adjust=False).mean().to_numpy()
    # quiet & forward
    ext = np.concatenate([pmid, np.full(600, np.nan)])
    rv60 = np.nanstd(np.where(np.isnan(np.diff(sliding_window_view(ext,600)[:n],axis=1)),0,np.diff(sliding_window_view(ext,600)[:n],axis=1)),axis=1)
    quiet = rv60 < np.nanmedian(rv60)
    fwe = np.concatenate([pmid, np.full(W, np.nan)])
    sw = sliding_window_view(fwe, W)[:n][:, 1:]
    full = ~np.isnan(sw).any(axis=1) & ~np.isnan(pmid)
    smax = np.where(full, np.nanmax(np.where(np.isnan(sw),-np.inf,sw),axis=1)-pmid, np.nan)
    smin = np.where(full, pmid-np.nanmin(np.where(np.isnan(sw),np.inf,sw),axis=1), np.nan)
    rng = np.where(full, smax+smin, np.nan)  # max|move| any direction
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
    # momentum
    r1 = pmid - np.roll(pmid,10); r1[:10] = np.nan
    r5 = pmid - np.roll(pmid,50); r5[:50] = np.nan
    r10 = pmid - np.roll(pmid,100); r10[:100] = np.nan
    sr1 = smid - np.roll(smid,10); sr1[:10] = np.nan
    sr5 = smid - np.roll(smid,50); sr5[:50] = np.nan
    # perp-spot obi diff z
    dobi = pob1 - sobi
    dm = pd.Series(dobi).rolling(6000, min_periods=600).median()
    dd = (pd.Series(dobi) - dm).abs().rolling(6000, min_periods=600).median()
    dobiz = ((pd.Series(dobi) - dm)/(1.4826*dd)).to_numpy()

    SIG = {}
    def q(x, p): return np.nanquantile(x, p)
    for nm, x in [("r1", r1), ("r5", r5), ("r10", r10), ("sr1", sr1), ("sr5", sr5)]:
        SIG[nm+"_cont"] = np.where(x>=q(x,0.99),1,np.where(x<=q(x,0.01),-1,0))
    SIG["dobi_z"] = np.where(dobiz>=3,1,np.where(dobiz<=-3,-1,0))
    SIG["k_obi5_30"] = np.where(kob5>=0.30,1,np.where(kob5<=-0.30,-1,0))
    for k in [k for k in list(SIG) ]:
        SIG[k+"_rev"] = (-SIG[k]).astype(int)
    ANY = {}
    ANY["any_hkburst"] = (tot5 >= q(tot5,0.995)).astype(int)
    ANY["any_sprx3"] = (pspr >= 3*sprmed).astype(int)
    ANY["any_micro1"] = (np.abs(micro) >= 1.0).astype(int)
    ANY["any_obiflip"] = ((pob1>=0.2)&(np.roll(pob1,W)<=-0.2) | (pob1<=-0.2)&(np.roll(pob1,W)>=0.2)).astype(int)
    ANY["any_drain30"] = ((pdr_u>=0.30)|(pdr_d>=0.30)).astype(int)
    ANY["any_rvhot"] = (rv60 >= q(rv60,0.90)).astype(int)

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
    for name, s in ANY.items():
        for regime, regm in [("quiet", quiet), ("all", np.ones(n,bool))]:
            mask = (s != 0) & valid & regm
            sup = np.zeros(n, bool); last = -SUPPRESS
            for i in np.where(mask)[0]:
                if i - last >= SUPPRESS: sup[i] = True; last = i
            ii = np.where(sup)[0]
            b12 = (rng>=12)&valid&regm; b20 = (rng>=20)&valid&regm
            for bk in range(5):
                sel = tbucket[ii]==bk
                if sel.sum() < 3: continue
                trows.append({"day":DAY,"sig":name,"regime":regime,"tbucket":bk,"n":int(sel.sum()),
                    "prec12": float((rng[ii[sel]]>=12).mean()),
                    "prec20": float((rng[ii[sel]]>=20).mean()),
                    "base12": float(b12[tbucket==bk].mean()),
                    "base20": float(b20[tbucket==bk].mean())})
    print(f"{DAY} ok {time.time()-t0:.0f}s sigs={len(SIG)+len(ANY)}", flush=True)

R = pd.DataFrame(rows); R.to_csv(f"{OUT}/extra2_all.csv", index=False)
T = pd.DataFrame(trows); T.to_csv(f"{OUT}/extra2_by_tslot.csv", index=False)
S = R.groupby(["sig","regime"]).agg(n=("n_sup","sum"),
    prec12=("prec_12","mean"), base12=("base_12","mean"),
    prec20=("prec_20","mean"), base20=("base_20","mean"),
    med_mv=("med_mv","mean"), lift12_min=("lift12","min"),
    days=("day","nunique")).reset_index()
S["alerts_day"] = (S["n"]/S["days"]).round(0)
S["lift12"] = (S["prec12"]/S["base12"]).round(2)
S["lift20"] = (S["prec20"]/S["base20"]).round(2)
pd.set_option("display.width", 260)
cols = ["sig","alerts_day","prec12","lift12","prec20","lift20","med_mv","lift12_min","days"]
for reg in ["quiet","all"]:
    print(f"\n===== {reg.upper()} (signed: cont=continuation, rev=reversal) =====")
    print(S[S.regime==reg].sort_values("lift20", ascending=False)[cols].to_string(index=False))

# t-slot rollup
T2 = T.groupby(["sig","regime","tbucket"]).apply(lambda g: pd.Series({
    "n": g.n.sum(),
    "prec12": np.average(g.prec12, weights=g.n),
    "prec20": np.average(g.prec20, weights=g.n),
    "base12": np.average(g.base12, weights=g.n)}), include_groups=False).reset_index()
T2["lift12"] = T2.prec12/T2.base12
print("\n===== T-INTO-SLOT (60s buckets), QUIET, any-direction =====")
P = T2[T2.regime=="quiet"].pivot_table(index="sig", columns="tbucket", values=["prec12","lift12","n"])
print(P.round(3).to_string())
print("\nbase12 by tbucket (quiet, weighted):")
print(T2[T2.regime=="quiet"].groupby("tbucket").apply(lambda g: np.average(g.base12, weights=g.n), include_groups=False).round(4).to_string())
print("\nsaved extra2_all.csv + extra2_by_tslot.csv")
