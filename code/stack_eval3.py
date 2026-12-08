"""Tiered maker-defense stack v3: proper stale-bin handling.
Per-bin staleness = bt - ts[last perp row]. Bins with staleness > 3s -> NaN (coverage gaps, no forward-fill).
Gate: live-book frozen run (identical mid while feed alive) > 600s -> skip day. 1203-type dead-feed days excluded.
Tiers: T1 micro1 | T2 sprx3+r5+r10 | T3 hkburst | T4 obiflip+drain30. Dev=11/24-11/30, Holdout=12/01-12/07."""
import pandas as pd, numpy as np, os, time
from numpy.lib.stride_tricks import sliding_window_view

RAW = os.path.expanduser("~/trading/data/raw")
OUT = os.path.expanduser("~/trading/research/premove")
BINW = 0.1; W = 20; SUP = 50; XSUP = 100; MAXSTALE = 3.0
DAYS = [f"2026{d}" for d in range(1124, 1131)] + [f"202612{dd:02d}" for dd in range(1, 8)]
DEV = set(DAYS[:7]); HOLD = set(DAYS[7:])
THRS = [12.0, 20.0]
rows = []; jrows = []; tier_rows = []

def maxrun(x):
    d = np.abs(np.diff(x))==0
    brk = (~d) | np.isnan(x[:-1]) | np.isnan(x[1:])
    pts = np.concatenate([[0], np.where(brk)[0]+1, [len(x)-1]])
    return np.diff(pts).max()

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
    live = idx >= 0
    stale = np.full(n, np.inf)
    stale[live] = bt[live] - perp.ts.values[idx[live]]
    good = stale <= MAXSTALE  # feed alive at this bin
    def gl(v):
        out = np.full(n, np.nan)
        m2 = idx>=0
        out[m2] = v[idx[m2]]
        out[~good] = np.nan
        return out
    pmid = gl(perp.mid.values)
    # live-book frozen run: max run of identical mid among good bins (only count runs fully inside live region)
    live_run = 0
    if good.sum() > 0:
        x = np.where(good, pmid, np.nan)
        live_run = maxrun(x)*BINW
    gap_run = 0
    # longest stale stretch
    dd = (~good).astype(int)
    if dd.sum():
        brk = good.astype(int)
        pts = np.concatenate([[0], np.where(brk)[0], [n]])
        gap_run = np.diff(pts).max()*BINW
    if live_run > 600:
        print(f"{DAY}: SKIP dead-feed (live frozen run {live_run:.0f}s, gap run {gap_run:.0f}s)"); continue
    pspr = gl(perp.spread.values)
    pob1 = gl(perp.obi_l1.values)
    pb1 = gl(perp.bid1_qty.values); pa1 = gl(perp.ask1_qty.values)
    okt = okxt.ts.values
    totw = np.where(okxt.side=="buy", okxt.sz.values, 0.0) + np.where(okxt.side=="sell", okxt.sz.values, 0.0)
    j = np.clip(np.searchsorted(bt, okt, side="right")-1, 0, n-1)
    totb = np.bincount(j, weights=totw, minlength=n)
    a2 = 1-np.exp(-BINW/2.0)
    tot5 = pd.Series(totb).ewm(alpha=a2, adjust=False).mean().to_numpy()
    ext = np.concatenate([pmid, np.full(600, np.nan)])
    rv60 = np.nanstd(np.where(np.isnan(np.diff(sliding_window_view(ext,600)[:n],axis=1)),0,np.diff(sliding_window_view(ext,600)[:n],axis=1)),axis=1)
    quiet = rv60 < np.nanmedian(rv60)
    fwe = np.concatenate([pmid, np.full(W, np.nan)])
    sw = sliding_window_view(fwe, W)[:n][:, 1:]
    full = ~np.isnan(sw).any(axis=1) & ~np.isnan(pmid)
    smax = np.where(full, np.nanmax(np.where(np.isnan(sw),-np.inf,sw),axis=1)-pmid, np.nan)
    smin = np.where(full, pmid-np.nanmin(np.where(np.isnan(sw),np.inf,sw),axis=1), np.nan)
    rng = np.where(full, smax+smin, np.nan)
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
    qm = valid & quiet
    for a_ in S:
        for b_ in S:
            A, B = S[a_]&qm, S[b_]&qm
            u = (A|B).sum()
            jrows.append({"day":DAY,"a":a_,"b":b_,"inter":int((A&B).sum()),"union":int(u)})
    TIER = {1:S["micro1"], 2:S["sprx3"]|S["r5"]|S["r10"], 3:S["hkburst"], 4:S["obiflip"]|S["drain30"]}
    hi_alert = {}
    for k in (2,3,4):
        hm = np.zeros(n, bool)
        for kk in range(1,k):
            mk = (TIER[kk] & qm).astype(float)
            if mk.sum():
                hm |= np.convolve(mk, np.ones(2*XSUP+1), mode="same") > 0
        hi_alert[k] = hm
    for regime, regm in [("quiet", qm), ("all", valid)]:
        last = {1:-10**9, 2:-10**9, 3:-10**9, 4:-10**9}
        alerts = []
        for i in range(n):
            if not regm[i]: continue
            fired = [k for k in (1,2,3,4) if TIER[k][i]]
            if not fired: continue
            k = min(fired)
            if i - last[k] < SUP: continue
            last[k] = i
            alerts.append((i,k))
        if not alerts: continue
        ai = np.array([x[0] for x in alerts]); at = np.array([x[1] for x in alerts])
        b12 = (rng>=12)&regm; b20 = (rng>=20)&regm
        for thr in THRS:
            ev = ((rng>=thr)&regm) & np.concatenate([[False], ~((rng>=thr)&regm)[:-1]])
            evi = np.where(ev)[0]
            ap = np.searchsorted(ai, evi, side="right")-1
            warned = (ap>=0) & (evi - ai[np.clip(ap,0,len(ai)-1)] <= W)
            tier_rows.append({"day":DAY,"regime":regime,"thr":thr,"n_alert":len(ai),
                "n_hit":int((rng[ai]>=thr).sum()),"n_events":int(len(evi)),"n_warned":int(warned.sum())})
        if regime=="quiet":
            for k in (1,2,3,4):
                sel_tot = at==k
                sel_inc = sel_tot.copy()
                if k>=2: sel_inc &= ~hi_alert[k][ai]
                for tag, sel in [("total",sel_tot), ("incr",sel_inc)]:
                    if sel.sum()==0: continue
                    rows.append({"day":DAY,"tier":k,"tag":tag,"n":int(sel.sum()),
                        "prec12": float((rng[ai[sel]]>=12).mean()),
                        "prec20": float((rng[ai[sel]]>=20).mean()),
                        "base12": float(b12.mean()), "base20": float(b20.mean())})
    print(f"{DAY} ok {time.time()-t0:.0f}s livefrac={good.mean():.2f} liverun={live_run:.0f}s gaprun={gap_run:.0f}s", flush=True)

J = pd.DataFrame(jrows)
PJ = J.groupby(["a","b"]).agg(i=("inter","sum"), u=("union","sum")).reset_index()
PJ["J"] = PJ.i/PJ.u
key = ["micro1","sprx3","r5","r10","hkburst","obiflip","drain30"]
PM = PJ[PJ.a.isin(key)&PJ.b.isin(key)].pivot_table(index="a", columns="b", values="J").reindex(key)[key]
print("\n===== CO-FIRE JACCARD (quiet, gated days) =====")
print(PM.round(2).to_string())

R = pd.DataFrame(rows); R.to_csv(f"{OUT}/stack3_tiers.csv", index=False)
R["split"] = np.where(R.day.isin(DEV), "dev", "holdout")
S = R.groupby(["tier","tag","split"]).apply(lambda g: pd.Series({
    "n": g.n.sum(), "alerts_day": g.n.sum()/g.day.nunique(),
    "prec12": np.average(g.prec12, weights=g.n),
    "prec20": np.average(g.prec20, weights=g.n),
    "base12": np.average(g.base12, weights=g.n),
    "base20": np.average(g.base20, weights=g.n)}), include_groups=False).reset_index()
S["lift12"] = S.prec12/S.base12; S["lift20"] = S.prec20/S.base20
print("\n===== PER-TIER quiet (total/incr) =====")
print(S.round(3).to_string(index=False))

T = pd.DataFrame(tier_rows)
T["split"] = np.where(T.day.isin(DEV), "dev", "holdout")
G = T.groupby(["regime","thr","split"]).apply(lambda g: pd.Series({
    "alerts_day": g.n_alert.sum()/g.day.nunique(),
    "prec": g.n_hit.sum()/g.n_alert.sum(),
    "recall": g.n_warned.sum()/g.n_events.sum(),
    "n_events_day": g.n_events.sum()/g.day.nunique()}), include_groups=False).reset_index()
print("\n===== COMBINED DEDUP STREAM =====")
print(G.round(4).to_string(index=False))
H = T[(T.regime=="quiet")&(T.thr==12)]
Hd = H.groupby(["day","split"]).apply(lambda g: pd.Series({
    "alerts": g.n_alert.iloc[0], "prec12": g.n_hit.iloc[0]/g.n_alert.iloc[0]}), include_groups=False).reset_index()
print("\ncombined quiet thr12 per-day:")
print(Hd.round(3).to_string(index=False))
T.to_csv(f"{OUT}/stack3_combined.csv", index=False)
print("\nsaved stack3_tiers.csv + stack3_combined.csv")
