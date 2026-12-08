"""Mine enriched PF flow signals from telonex fills (maker/taker/type/size/timing).
Clock: fills ts = BSC block time (1s granularity) — measure offset vs perp clock via
cross-corr with our recorder's PF flow (PM clock, +550ms known)."""
import pandas as pd, numpy as np, os, time
from numpy.lib.stride_tricks import sliding_window_view

RAW = os.path.expanduser("~/trading/data/raw")
FILLS = "/Volumes/ARCHIVE/scratch/obi_tlx/fills"
OUT = os.path.expanduser("~/trading/research/premove")
BINW = 0.1; W = 20; SUPPRESS = 50
DAYS = [f"2026{d}" for d in range(1123, 1131)] + [f"202612{dd:02d}" for dd in range(1, 6)]  # fills end 12/5
TRAIN_DAYS = set(DAYS[:7]); TEST_DAYS = set(DAYS[7:])
MOVE_THRS = [12.0, 20.0]

# taker address scores (train phase)
taker_stat = {}   # addr -> [n_fills, n_hit]
rows = []
diag_done = False

for DAY in DAYS:
    t0 = time.time()
    try:
        perp = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_perp_{DAY}.parquet", columns=["ts","mid"])
        pftr = pd.read_parquet(f"{RAW}/updown/btc5m_trades_{DAY}.parquet", columns=["ts","token","side","size"])
        F = pd.read_parquet(f"{FILLS}/{DAY}.parquet")
    except Exception as e:
        print(f"{DAY}: load fail {e}"); continue
    # clean perp hours
    t = perp.ts.values
    keep = np.zeros(len(t), bool)
    T0D = np.floor(t.min()/3600)*3600
    for h in range(24):
        m = (t >= T0D+h*3600) & (t < T0D+(h+1)*3600)
        if m.sum() < 100: continue
        if len(np.unique(np.floor(t[m]/0.2)))/18000 >= 0.90: keep |= m
    perp = perp[keep]
    if len(perp) < 1_000_000: continue
    # fills diagnostics + dir
    F = F[F.st % 300 == 0]
    if not diag_done:
        print(f"diag {DAY}: fills rows {len(F):,}, unique st {F.st.nunique()}, takers {F.taker.nunique():,}, makers {F.maker.nunique():,}")
        print("  tside x mirrored crosstab:", pd.crosstab(F.tside, F.mirrored).to_dict())
        print("  is_file taker frac:", float(F.t_is_file.mean()))
        diag_done = True
    dirn = np.where(F.tside=="buy", 1.0, -1.0) * np.where(F.mirrored, -1.0, 1.0)
    Fts = F.ts.values/1e6
    Famt = F.amt.values * dirn
    Fabs = np.abs(Famt)
    Ftaker = F.taker.values; Fmaker = F.maker.values; Ftfile = F.t_is_file.values

    # grid
    tmin = max(perp.ts.min(), Fts.min()) + 65
    tmax = min(perp.ts.max(), Fts.max()) - 5
    bins = np.arange(np.ceil(tmin/BINW), np.floor(tmax/BINW)).astype("int64")
    bt = bins*BINW; n = len(bins)
    def gl(t, v):
        idx = np.searchsorted(t, bt+BINW, side="right")-1
        out = np.full(n, np.nan); m = idx>=0
        out[m] = v[idx[m]]; return out
    pmid = gl(perp.ts.values, perp.mid.values)

    # ---- clock offset: fills-flow(1s bins, chain ts) vs recorder PF net flow (PM clock -> perp +550ms)
    pf_sgn = np.where(pftr.side=="BUY",1.0,-1.0)*np.where(pftr.token=="up",1.0,-1.0)
    pf_t = pftr.ts.values + 0.550  # to perp clock
    cbp = np.concatenate([[0.0], np.cumsum(pftr["size"].values*pf_sgn)])
    s1 = np.arange(np.ceil(bt[0]), bt[-1], 1.0)
    pos1 = np.searchsorted(Fts, s1+1.0, side="right")
    f1 = np.concatenate([[0.0], np.cumsum(Famt)])[pos1]  # chain-clock flow per 1s
    pos1p = np.searchsorted(pf_t, s1+1.0, side="right")
    p1 = cbp[pos1p]  # perp-clock flow per 1s
    best = (0, -9)
    for lag in range(-10, 11):
        a = f1[:len(f1)-10]; b = p1[max(0,lag):max(0,lag)+len(a)] if lag>=0 else p1[:len(p1)+lag]
        L = min(len(a), len(b)); a, b = a[:L]-np.mean(a[:L]), b[:L]-np.mean(b[:L])
        c = float(np.mean(a*b)/(a.std()*b.std()+1e-12))
        if c > best[1]: best = (lag, c)
    chain_offset = best[0]  # fills_chain_ts + offset = perp clock (seconds)
    if DAY == DAYS[0]:
        print(f"chain offset vs perp clock: {chain_offset:+.0f}s corr={best[1]:.3f}")
    FtsA = Fts + chain_offset  # aligned to perp clock

    # forward move
    fwe = np.concatenate([pmid, np.full(W, np.nan)])
    sw = sliding_window_view(fwe, W)[:n][:, 1:]
    full = ~np.isnan(sw).any(axis=1) & ~np.isnan(pmid)
    smax = np.where(full, np.nanmax(np.where(np.isnan(sw),-np.inf,sw),axis=1)-pmid, np.nan)
    smin = np.where(full, pmid-np.nanmin(np.where(np.isnan(sw),np.inf,sw),axis=1), np.nan)
    valid = full
    ext = np.concatenate([pmid, np.full(600, np.nan)])
    rv60 = np.nanstd(np.where(np.isnan(np.diff(sliding_window_view(ext,600)[:n],axis=1)),0,np.diff(sliding_window_view(ext,600)[:n],axis=1)),axis=1)
    quiet = rv60 < np.nanmedian(rv60)

    # fills aligned position arrays
    posA = np.searchsorted(FtsA, bt+BINW, side="right")
    def roll_cum(vals, w):
        cb = np.concatenate([[0.0], np.cumsum(vals)])
        return cb[np.clip(posA,0,len(cb)-1)] - cb[np.clip(posA-w,0,len(cb)-1)]

    W10 = 100
    net10 = roll_cum(Famt, W10)
    net10_big = roll_cum(np.where(Fabs>=100, Famt, 0.0), W10)
    net10_nonfile = roll_cum(np.where(~Ftfile, Famt, 0.0), W10)
    cnt10 = roll_cum(np.ones(len(Famt)), W10)

    # top-1 taker share in trailing 10s (per bin): do via per-bin grouping on 1s step for speed
    # approximate on 1s grid then forward-fill to 100ms
    s1b = np.arange(np.ceil(bt[0]/1)*1, bt[-1], 1.0)
    p1A = np.searchsorted(FtsA, s1b+1.0, side="right")
    p0A = np.searchsorted(FtsA, s1b-9.0, side="left")
    top_share = np.full(len(s1b), np.nan); top_dir = np.zeros(len(s1b))
    topmaker_share = np.full(len(s1b), np.nan); mk_dir = np.zeros(len(s1b))
    for i in range(len(s1b)):
        j0, j1 = p0A[i], p1A[i]
        if j1 - j0 < 3: continue
        sub_t = Ftaker[j0:j1]; sub_a = Fabs[j0:j1]; sub_d = Famt[j0:j1]
        import numpy as _np
        u, inv = _np.unique(sub_t, return_inverse=True)
        sums = _np.zeros(len(u)); _np.add.at(sums, inv, sub_a)
        k = _np.argmax(sums)
        top_share[i] = sums[k]/sub_a.sum()
        msub = sub_d[inv==k]
        top_dir[i] = 1 if msub.sum()>=0 else -1
        u2, inv2 = _np.unique(Fmaker[j0:j1], return_inverse=True)
        sums2 = _np.zeros(len(u2)); _np.add.at(sums2, inv2, sub_a)
        k2 = _np.argmax(sums2)
        topmaker_share[i] = sums2[k2]/sub_a.sum()
        mk_dir[i] = top_dir[i]  # maker toxicity sign aligns with taker pressure
    def ffil(x):
        idx = np.searchsorted(s1b, bt, side="right")-1
        out = np.full(n, np.nan); m = idx>=0
        out[m] = x[idx[m]]; return out
    top_share = ffil(top_share); top_dir = ffil(top_dir)
    topmaker_share = ffil(topmaker_share); mk_dir = ffil(mk_dir)

    # informed taker flow (train/test addresses)
    if DAY in TRAIN_DAYS:
        # per-fill forward move (2s, perp clock) for scoring
        pf_pos = np.searchsorted(perp.ts.values, FtsA + 2.0)
        pf_pos0 = np.searchsorted(perp.ts.values, FtsA)
        pm = perp.mid.values
        fw = np.full(len(Famt), np.nan)
        mvalid = (pf_pos < len(pm)) & (pf_pos0 < len(pm)) & (pf_pos > pf_pos0)
        fw[mvalid] = np.where(dirn[mvalid]>0, pm[pf_pos[mvalid]]-pm[pf_pos0[mvalid]], pm[pf_pos0[mvalid]]-pm[pf_pos[mvalid]])
        hit = (fw >= 12.0)
        for a, h, sz in zip(Ftaker, hit, Fabs):
            stt = taker_stat.setdefault(a, [0.0, 0.0, 0.0])
            stt[0] += 1; stt[1] += float(h); stt[2] += sz
    # top informed addresses from train stats
    if not taker_stat:
        informed = set()
    else:
        cand = [(a, v[1]/v[0], v[0]) for a, v in taker_stat.items() if v[0] >= 30]
        cand.sort(key=lambda x: -x[1])
        informed = set(a for a, hr, c in cand[:80])
    inf_mask = np.isin(Ftaker, list(informed)) if informed else np.zeros(len(Famt), bool)
    net10_inf = roll_cum(np.where(inf_mask, Famt, 0.0), W10)

    SIG = {}
    SIG["F1_flow10"] = np.where(net10>=150,1,np.where(net10<=-150,-1,0))
    SIG["F2_topshare"] = np.where((top_share>=0.6)&(top_dir!=0), top_dir, 0)
    SIG["F3_big10"] = np.where(net10_big>=100,1,np.where(net10_big<=-100,-1,0))
    SIG["F4_nonfile"] = np.where(net10_nonfile>=150,1,np.where(net10_nonfile<=-150,-1,0))
    SIG["F5_burst"] = np.where((cnt10>=40)&(net10>=50),1,np.where((cnt10>=40)&(net10<=-50),-1,0))
    SIG["F6_makerhit"] = np.where((topmaker_share>=0.5)&(mk_dir!=0), mk_dir, 0)
    SIG["F7_inf"] = np.where(net10_inf>=100,1,np.where(net10_inf<=-100,-1,0)) if informed else np.zeros(n,"int64")

    for name, s in SIG.items():
        for regime, regm in [("quiet", quiet), ("all", np.ones(n,bool))]:
            mask = (s != 0) & valid & regm
            sup = np.zeros(n, bool); last = -SUPPRESS
            for i in np.where(mask)[0]:
                if i - last >= SUPPRESS: sup[i] = True; last = i
            ii = np.where(sup)[0]
            A = (sw[ii] - pmid[ii,None]) * s[ii,None]
            mv = np.nanmax(A, axis=1)
            r = {"day":DAY,"sig":name,"regime":regime,"n":int(sup.sum()),
                 "prec12": float((mv>=12).mean()) if len(ii) else np.nan,
                 "prec20": float((mv>=20).mean()) if len(ii) else np.nan,
                 "base12": float(((np.maximum(smax,smin)>=12)&valid&regm).mean()),
                 "base20": float(((np.maximum(smax,smin)>=20)&valid&regm).mean()),
                 "med_mv": float(np.nanmedian(mv)) if len(ii) else np.nan,
                 "split": "train" if DAY in TRAIN_DAYS else "test"}
            rows.append(r)
    print(f"{DAY} ok {time.time()-t0:.0f}s informed={len(informed)}", flush=True)

R = pd.DataFrame(rows)
R.to_csv(f"{OUT}/fills_signals.csv", index=False)
for split in ["train","test"]:
    S = R[R.split==split].groupby(["sig","regime"]).agg(n=("n","sum"), prec12=("prec12","mean"),
        prec20=("prec20","mean"), base12=("base12","mean"), base20=("base20","mean"),
        med_mv=("med_mv","mean"), days=("day","nunique")).reset_index()
    S["alerts_day"] = (S["n"]/S["days"]).round(0)
    S["lift12"] = (S["prec12"]/S["base12"]).round(2)
    S["lift20"] = (S["prec20"]/S["base20"]).round(2)
    pd.set_option("display.width", 220)
    print(f"\n===== {split.upper()} =====")
    print(S.sort_values(["regime","lift20"], ascending=[True,False])[["sig","regime","alerts_day","prec12","lift12","prec20","lift20","med_mv","days"]].to_string(index=False))
