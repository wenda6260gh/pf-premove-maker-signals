"""Per-fill forensic for the five makers (BTC 5m updown), 12 days.

Timing: fills chain ts (1s grain) -> per-slot lag vs own obi mid (PM clock) -> +0.55s to perp clock.
Pre-fill window (definitely before fill): [chain+lag-2.0s, chain+lag) on perp clock.
Loss: mark to prob mid at +10s from own obi (PM clock).
Signals replayed: micro_0.6/1.5$, sprx3, obiflip, drain30, okx2s500 (perp grid, perp clock).
"""
import pandas as pd, numpy as np, os, time
from numpy.lib.stride_tricks import sliding_window_view

RAW = os.path.expanduser("~/trading/data/raw")
FILLS = "/Volumes/ARCHIVE/scratch/obi_tlx/fills"
OUT = os.path.expanduser("~/trading/research/premove")
BINW = 0.1; W = 20
DAYS = [f"2026{d}" for d in range(1123, 1131)] + [f"202612{dd:02d}" for dd in range(1, 6)]
PM2PERP = 0.550

MAKERS = {
    "0x5e498154448608c826e005c93533b827cbb6377e": "QB",
    "0x7d32c568a9bea1714036972601c51f4902c67091": "Emos",
    "0x1cff961fd72316f849d196b00a5edb7a3c49336d": "1cff",
    "0x3872eaf6ca6c4393e25fe360540ab793ca839d1d": "3872",
    "0xc564afe8c8ff7d222999bc6c3b2b42b265a015fd": "c564",
}

def signals_for_day(perp, spot, okxt):
    t = perp.ts.values
    keep = np.zeros(len(t), bool)
    T0D = np.floor(t.min()/3600)*3600
    for h in range(24):
        m = (t >= T0D+h*3600) & (t < T0D+(h+1)*3600)
        if m.sum() < 100: continue
        if len(np.unique(np.floor(t[m]/0.2)))/18000 >= 0.90: keep |= m
    perp = perp[keep]
    if len(perp) < 1_000_000: return None
    spot["ts"] = spot.ts + 0.050
    tmin = max(perp.ts.min(), spot.ts.min()) + 5
    tmax = min(perp.ts.max(), spot.ts.max()) - 5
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
    spr = np.where(np.isnan(pspr), 0.1, pspr)
    micro = ((pmid + spr/2)*pb1 + (pmid - spr/2)*pa1) / np.where(pb1+pa1>0, pb1+pa1, np.nan) - pmid
    def drain(q):
        base = np.roll(q, W); base[:W] = np.nan
        return (base - q) / np.where(base > 0, base, np.nan)
    pdr_u, pdr_d = drain(pa1), drain(pb1)
    sprmed = np.nanmedian(pspr)
    SIG = {
        "micro06": np.where(micro>=0.6,1,np.where(micro<=-0.6,-1,0)),
        "micro15": np.where(micro>=1.5,1,np.where(micro<=-1.5,-1,0)),
        "sprx3":   np.where(pspr>=3*sprmed, np.where(pob1>=0,1,-1), 0),
        "obiflip": np.where((pob1>=0.2)&(np.roll(pob1,W)<=-0.2),1,np.where((pob1<=-0.2)&(np.roll(pob1,W)>=0.2),-1,0)),
        "drain30": np.where(pdr_u>=0.30,1,np.where(pdr_d>=0.30,-1,0)),
        "okx500":  np.where(net2s>=500,1,np.where(net2s<=-500,-1,0)),
    }
    return bt, SIG

all_fill_rows = []
for DAY in DAYS:
    t0 = time.time()
    try:
        perp = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_perp_{DAY}.parquet", columns=["ts","mid","spread","obi_l1","bid1_qty","ask1_qty"])
        spot = pd.read_parquet(f"{RAW}/perp/BN_BTCUSDT_spot_{DAY}.parquet", columns=["ts"])
        okxt = pd.read_parquet(f"{RAW}/perp/OKX_BTC-USDT-SWAP_trades_{DAY}.parquet", columns=["ts","sz","side"])
        F = pd.read_parquet(f"{FILLS}/{DAY}.parquet")
        obi = pd.read_parquet(f"{RAW}/updown/btc5m_obi_{DAY}.parquet", columns=["ts","up_bid","up_ask"])
    except Exception as e:
        print(f"{DAY}: load fail {e}"); continue
    print(f"{DAY}: loaded ({time.time()-t0:.0f}s)", flush=True)
    F["who"] = F.maker.map(MAKERS)
    mine = F[F.who.notna()].copy().reset_index(drop=True)
    if len(mine) == 0: continue
    r = signals_for_day(perp, spot, okxt)
    if r is None: continue
    bt, SIG = r

    # obi prob mid per (slot, second) [PM clock]
    # obi prob mid per (slot, second) [PM clock] — pure numpy, fast
    slot = np.floor(obi.ts.to_numpy()/300).astype("int64")*300
    sec = np.floor(obi.ts.to_numpy()).astype("int64")
    ub = obi.up_bid.to_numpy(); ua = obi.up_ask.to_numpy()
    midv = np.where((ub>0)&(ua>0), (ub+ua)/2, np.nan)
    del obi
    order = np.lexsort((sec, slot))
    slot_s, sec_s, mid_s = slot[order], sec[order], midv[order]
    key = slot_s*np.int64(10**10) + sec_s
    lastmask = np.ones(len(key), bool); lastmask[:-1] = key[1:] != key[:-1]
    li = np.where(lastmask)[0]
    slot_l, sec_l, mid_l = slot_s[li], sec_s[li], mid_s[li]
    # group slices per slot
    gm = {}
    bs = np.searchsorted(slot_l, np.unique(slot_l))
    uslot = np.unique(slot_l)
    starts = np.searchsorted(slot_l, uslot)
    ends = np.searchsorted(slot_l, uslot, side="right")
    for u, a, b in zip(uslot, starts, ends):
        gm[int(u)] = (sec_l[a:b], mid_l[a:b])
    print(f"{DAY}: obi grid ({time.time()-t0:.0f}s)", flush=True)

    # fills per (slot, chain sec) vwap — vectorized
    mine["csec"] = (mine.ts.values/1e6).astype("int64")
    mine["pxamt"] = mine.px * mine.amt
    g1 = mine.groupby(["st","csec"]).agg(s_pxamt=("pxamt","sum"), s_amt=("amt","sum"))
    fv = (g1.s_pxamt / g1.s_amt).rename("fpx")
    fc = g1.s_amt.rename("fam")

    # per-slot lag: corr(fpx(chain sec), mid(slot, chain sec + L)) max over L in [-5, 35]
    lags = {}
    for sl, g in fv.groupby(level=0):
        secs = g.index.get_level_values(1).to_numpy()
        px = g.to_numpy()
        best = (0, 0.0)
        mm = gm.get(int(sl))
        if mm is None:
            continue
        msec, mval = mm
        for L in range(-5, 36):
            # fills at chain sec s align to obi sec s+L
            pos = np.searchsorted(msec, secs+L)
            okm = (pos < len(msec)) & (msec[np.clip(pos,0,len(msec)-1)] == secs+L)
            if okm.sum() < 30: continue
            a, b = px[okm], mval[pos[okm]]
            if np.std(a) < 1e-6 or np.std(b) < 1e-6: continue
            c = float(np.corrcoef(a, b)[0,1])
            if c > best[1]: best = (L, c)
        if best[1] >= 0.5:
            lags[sl] = best[0]
    if len(lags) > 100 and not globals().get("_diag_done"):
        globals()["_diag_done"] = True
        lv = np.array(list(lags.values()))
        print(f"lag diag {DAY}: slots {len(lags)}, lag p10={np.percentile(lv,10):.0f} p50={np.percentile(lv,50):.0f} p90={np.percentile(lv,90):.0f}")

    # mark fills
    mine["lag"] = mine.st.map(lags)
    mine = mine[mine.lag.notna()].copy().reset_index(drop=True)
    mine["pm_sec"] = mine.csec + mine.lag                 # PM clock second start
    mine["t_perp"] = mine.pm_sec + PM2PERP                # perp-clock earliest fill moment
    mine["mdir"] = -np.where(mine.tside=="buy",1.0,-1.0) * np.where(mine.mirrored,-1.0,1.0)  # maker up-equiv dir
    # prob mid at fill and +10s from obi (PM clock)
    mid_at = np.full(len(mine), np.nan); mid_10 = np.full(len(mine), np.nan)
    for sl, g in mine.groupby("st"):
        mm = gm.get(int(sl))
        if mm is None: continue
        msec, mval = mm
        p0 = np.searchsorted(msec, g.pm_sec.values, side="right")-1
        p1 = np.searchsorted(msec, g.pm_sec.values+10, side="right")-1
        i0 = g.index.to_numpy()
        ok0 = p0 >= 0; ok1 = p1 >= 0
        mid_at[i0[ok0]] = mval[p0[ok0]]
        mid_10[i0[ok1]] = mval[p1[ok1]]
    mine["mid_at"] = mid_at; mine["mid_10"] = mid_10
    mine["loss_ps"] = (mine.mid_10 - mine.px) * mine.mdir   # $/share, + = profit
    mine["loss_usd"] = mine.loss_ps * mine.amt

    # signal state at end of definite pre-window [t_perp-2.0, t_perp)
    for nm, sarr in SIG.items():
        w = np.zeros(len(mine), "int64")
        i0 = np.searchsorted(bt, mine.t_perp.values - 2.0)
        i1 = np.searchsorted(bt, mine.t_perp.values) - 1
        ok = (i1 >= i0) & (i0 >= 0) & (i1 < len(bt))
        # last signal value in window
        w[ok] = sarr[i1[ok]]
        mine[f"pre_{nm}"] = w
        w5 = np.zeros(len(mine), "int64")
        j0 = np.searchsorted(bt, mine.t_perp.values - 5.0)
        j1 = np.searchsorted(bt, mine.t_perp.values - 3.0) - 1
        ok5 = (j1 >= j0) & (j0 >= 0) & (j1 < len(bt))
        w5[ok5] = sarr[j1[ok5]]
        mine[f"pre5_{nm}"] = w5
    # per-fill forward perp move in against-direction over [t, t+2s)
    pm_arr = perp.mid.values; pt_arr = perp.ts.values
    tva = mine.t_perp.values
    dirv = (-mine.mdir.values).astype("float64")
    seg = np.full((len(mine), 20), np.nan)
    for k in range(20):
        q = np.searchsorted(pt_arr, tva + (k+1)*0.1, side="right") - 1
        okk = (q >= 0) & (q < len(pm_arr))
        seg[okk, k] = pm_arr[q[okk]]
    base_q = np.searchsorted(pt_arr, tva, side="right") - 1
    okb = (base_q >= 0) & (base_q < len(pm_arr))
    dev = (seg - pm_arr[np.clip(base_q, 0, len(pm_arr)-1)][:, None]) * dirv[:, None]
    dev[~okb] = np.nan
    mine["perp_fwd_against"] = np.nanmax(dev, axis=1)
    all_fill_rows.append(mine[["who","st","csec","t_perp","px","amt","mdir","mid_at","mid_10","loss_ps","loss_usd","mirrored","tside","perp_fwd_against"] +
                              [f"pre_{n}" for n in SIG] + [f"pre5_{n}" for n in SIG]].assign(day=DAY))
    print(f"{DAY}: my fills {len(mine):,} loss$ {mine.loss_usd.sum():,.0f} ({time.time()-t0:.0f}s)", flush=True)

M = pd.concat(all_fill_rows, ignore_index=True)
M.to_pickle(f"{OUT}/maker_fills.pkl")
print("\n=== saved maker_fills.pkl ===")
print(M.groupby("who").agg(fills=("amt","size"), shares=("amt","sum"),
      pnl_10s=("loss_usd","sum"), loss_fills=("loss_usd", lambda s: int((s<0).sum())),
      big_loss=("loss_usd", lambda s: int((s<=-10).sum()))).to_string())
