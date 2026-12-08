#!/usr/bin/env python3
"""pf25_features.py — extract PF books25 book-change features per day (Mac).

books25 = full 25-level Up-token book update stream per 5m slot (~12 upd/s).
Output: ~/trading/research/pf25/feat_<day>.npz
  per-day dict: for each feature a (288, 300) float16/float32 array (1s grid),
  slot_t0 (288,) int64 epoch-sec, qc notes. Price-space in CENTS.
Grid: compute at 100ms, store at 1s (state=last, intensity=sum, age=last).
Staleness: bin whose last book update is >3s old -> NaN (state & labels).
"""
import numpy as np, pandas as pd, os, sys, glob, time
import multiprocessing as mp

BASE = "/Volumes/ARCHIVE/scratch/queue_race/trackB/books25"
OUT = os.path.expanduser("~/trading/research/pf25")
BIDP = [f"bid_price_{i}" for i in range(25)]
BIDS = [f"bid_size_{i}" for i in range(25)]
ASKP = [f"ask_price_{i}" for i in range(25)]
ASKS = [f"ask_size_{i}" for i in range(25)]
COLS = BIDP + BIDS + ASKP + ASKS
NB = 3000   # 100ms bins / slot
SEC = 300   # seconds / slot
STALE = 3.0

FEATS = [
    "mid_c", "spr_c", "microdev_c", "obi1", "obi3", "obi5",
    "dnear_b", "dnear_a", "l1sz_b", "l1sz_a",
    "d_l1sz_b1", "d_l1sz_a1", "d_dnear_b1", "d_dnear_a1",
    "mom1_c", "mom5_c",
    "n_upd", "n_thru_b", "n_thru_a", "flow_b", "flow_a",
    "age_s",
    "maxup2_c", "maxdn2_c", "dmid2_c", "maxup5_c", "maxdn5_c", "dmid5_c",
]
F16 = [f for f in FEATS if f != "mid_c"]


def slot_arrays(path):
    """-> dict of (300,) 1s arrays for one slot file."""
    t0 = int(os.path.basename(path).replace(".parquet", ""))
    df = pd.read_parquet(path, columns=["timestamp_us"] + COLS)
    ts = df["timestamp_us"].to_numpy(np.float64) / 1e6
    rel = ts - t0
    keep = (rel >= 0) & (rel < SEC + 0.05)
    df = df.loc[keep].reset_index(drop=True)
    rel = rel[keep]
    o = df[COLS].apply(pd.to_numeric, errors="coerce")
    bp = o[BIDP].to_numpy(np.float64)
    bs = o[BIDS].to_numpy(np.float64)
    ap = o[ASKP].to_numpy(np.float64)
    az = o[ASKS].to_numpy(np.float64)
    n = len(df)

    out = {}
    if n < 2:
        for f in FEATS:
            out[f] = np.full(SEC, np.nan)
        out["mid_c"] = out["mid_c"].astype(np.float32)
        return t0, out

    bpx0, apx0 = bp[:, 0], ap[:, 0]
    bsz0, asz0 = bs[:, 0], az[:, 0]
    mid = (bpx0 + apx0) / 2.0
    spr = apx0 - bpx0
    tot0 = bsz0 + asz0
    micro = np.where(tot0 > 0, (apx0 * bsz0 + bpx0 * asz0) / np.maximum(tot0, 1e-9), mid)
    microdev = (micro - mid) * 100.0
    s3b, s3a = bs[:, :3].sum(1), az[:, :3].sum(1)
    s5b, s5a = bs[:, :5].sum(1), az[:, :5].sum(1)
    t3 = s3b + s3a
    t5 = s5b + s5a
    obi1 = np.where(tot0 > 0, (bsz0 - asz0) / tot0, 0.0)
    obi3 = np.where(t3 > 0, (s3b - s3a) / t3, 0.0)
    obi5 = np.where(t5 > 0, (s5b - s5a) / t5, 0.0)
    dnear_b = np.where(bp >= bpx0[:, None] - 0.02, bs, 0.0).sum(1)
    dnear_a = np.where(ap <= apx0[:, None] + 0.02, az, 0.0).sum(1)

    # trade-through + L1 flow proxies from consecutive-row diffs
    d_bp = np.diff(bpx0, prepend=bpx0[0])
    d_ap = np.diff(apx0, prepend=apx0[0])
    d_bs = np.diff(bsz0, prepend=bsz0[0])
    d_as = np.diff(asz0, prepend=asz0[0])
    thru_b = (d_bp != 0).astype(np.float64)          # bid L1 px moved (sell sweep/reprice)
    thru_a = (d_ap != 0).astype(np.float64)          # ask L1 px moved (buy sweep)
    flow_b = np.where((d_bp == 0) & (d_bs < 0), -d_bs, 0.0)   # shares lifted at bid
    flow_a = np.where((d_ap == 0) & (d_as < 0), -d_as, 0.0)   # shares lifted at ask

    # ---- bin to 100ms ----
    b = np.floor(rel * 10).astype(np.int64)
    b = np.clip(b, 0, NB - 1)
    last = np.full(NB, -1, np.int64)
    np.maximum.at(last, b, np.arange(n))
    cnt = np.bincount(b, minlength=NB).astype(np.float64)

    def state_of(v):
        s = np.full(NB, np.nan)
        m = last >= 0
        s[m] = v[last[m]]   # s indexed by BIN, value taken from ROW
        return s

    mid_b = state_of(mid * 100.0)
    spr_b = state_of(spr * 100.0)
    micro_b = state_of(microdev)
    obi1_b = state_of(obi1)
    obi3_b = state_of(obi3)
    obi5_b = state_of(obi5)
    dnb_b = state_of(dnear_b)
    dna_b = state_of(dnear_a)
    lb_b = state_of(bsz0)
    la_b = state_of(asz0)
    thrub_b = np.bincount(b, weights=thru_b, minlength=NB)
    thrua_b = np.bincount(b, weights=thru_a, minlength=NB)
    flowb_b = np.bincount(b, weights=flow_b, minlength=NB)
    flowa_b = np.bincount(b, weights=flow_a, minlength=NB)
    # staleness: age at each 100ms bin end
    last_ts = np.full(NB, np.nan)
    m = last >= 0
    last_ts[m] = rel[last[m]]
    grid = (np.arange(NB) + 1) / 10.0
    age_b = grid - last_ts

    # forward-fill for change/label math, but mark stale origin bins later
    def ffill(s):
        x = s.copy()
        m = np.isnan(x)
        if m.all():
            return x
        idx = np.where(~m, np.arange(NB), 0)
        np.maximum.accumulate(idx, out=idx)
        x[m] = x[idx[m]]
        return x

    midf = ffill(mid_b)
    sprf = ffill(spr_b)
    micf = ffill(micro_b)
    obi1f = ffill(obi1_b)
    dnbf = ffill(dnb_b)
    dnaf = ffill(dna_b)
    lbbf = ffill(lb_b)
    labf = ffill(la_b)

    def lag_diff(s, k):
        d = np.full(NB, np.nan)
        d[k:] = s[k:] - s[:-k]
        return d

    # midf is already in CENTS (mid_b = mid*100); no further scaling
    dl1b = lag_diff(lbbf, 10)   # 1s, shares
    dl1a = lag_diff(labf, 10)
    ddnb = lag_diff(dnbf, 10)
    ddna = lag_diff(dnaf, 10)
    mom1 = lag_diff(midf, 10)
    mom5 = lag_diff(midf, 50)

    s = pd.Series(midf)
    def futmax(h):
        r = s.iloc[::-1].rolling(h, min_periods=1).max().iloc[::-1]
        return (r.shift(-1).to_numpy() - midf)
    def futmin(h):
        r = s.iloc[::-1].rolling(h, min_periods=1).min().iloc[::-1]
        return (midf - r.shift(-1).to_numpy())
    def fwd(h):
        return s.shift(-h).to_numpy() - midf

    up2, dn2 = futmax(20), futmin(20)
    up5, dn5 = futmax(50), futmin(50)
    dm2 = fwd(20)
    dm5 = fwd(50)

    # stale origin mask at 100ms
    stale100 = age_b > STALE
    for arr in (mid_b, spr_b, micro_b, obi1_b, obi3_b, obi5_b, dnb_b, dna_b, lb_b, la_b):
        arr[stale100] = np.nan
    dl1b[stale100] = np.nan
    dl1a[stale100] = np.nan
    ddnb[stale100] = np.nan
    ddna[stale100] = np.nan
    mom1[stale100] = np.nan
    mom5[stale100] = np.nan
    up2[stale100] = np.nan
    dn2[stale100] = np.nan
    dm2[stale100] = np.nan
    up5[stale100] = np.nan
    dn5[stale100] = np.nan
    dm5[stale100] = np.nan

    # ---- compress 100ms -> 1s (all float32: size cols can exceed f16 range) ----
    def sec_last(x):
        return x.reshape(SEC, 10)[:, -1]
    def sec_sum(x):
        return x.reshape(SEC, 10).sum(1)

    out["mid_c"] = sec_last(mid_b).astype(np.float32)
    out["spr_c"] = sec_last(spr_b)
    out["microdev_c"] = sec_last(micro_b)
    out["obi1"] = sec_last(obi1_b)
    out["obi3"] = sec_last(obi3_b)
    out["obi5"] = sec_last(obi5_b)
    out["dnear_b"] = sec_last(dnb_b)
    out["dnear_a"] = sec_last(dna_b)
    out["l1sz_b"] = sec_last(lb_b)
    out["l1sz_a"] = sec_last(la_b)
    out["d_l1sz_b1"] = sec_last(dl1b)
    out["d_l1sz_a1"] = sec_last(dl1a)
    out["d_dnear_b1"] = sec_last(ddnb)
    out["d_dnear_a1"] = sec_last(ddna)
    out["mom1_c"] = sec_last(mom1)
    out["mom5_c"] = sec_last(mom5)
    out["n_upd"] = sec_sum(cnt)
    out["n_thru_b"] = sec_sum(thrub_b)
    out["n_thru_a"] = sec_sum(thrua_b)
    out["flow_b"] = sec_sum(flowb_b)
    out["flow_a"] = sec_sum(flowa_b)
    out["age_s"] = sec_last(age_b)
    out["maxup2_c"] = sec_last(up2)
    out["maxdn2_c"] = sec_last(dn2)
    out["dmid2_c"] = sec_last(dm2)
    out["maxup5_c"] = sec_last(up5)
    out["maxdn5_c"] = sec_last(dn5)
    out["dmid5_c"] = sec_last(dm5)
    return t0, out


def run_day(day):
    files = sorted(glob.glob(f"{BASE}/{day}/*.parquet"))
    if not files:
        print(f"{day}: no files", flush=True)
        return
    t = time.time()
    res = {}
    with mp.Pool(8) as pool:
        for t0, out in pool.imap_unordered(slot_arrays, files, chunksize=8):
            res[t0] = out
    slots = sorted(res.keys())
    D = {}
    nslots = 288
    for f in FEATS:
        arr = np.full((nslots, SEC), np.nan, np.float32)
        for i, t0 in enumerate(slots[:nslots]):
            arr[i, : len(res[t0][f])] = res[t0][f]
        D[f] = arr
    D["slot_t0"] = np.array(slots[:nslots], np.int64)
    D["nslots"] = np.int64(len(slots))
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(f"{OUT}/feat_{day}.npz", **D)
    mid = D["mid_c"]
    live = np.isfinite(mid).mean()
    qc = f"{day}: slots={len(slots)} livefrac={live:.3f} secs/slot={np.isfinite(mid).sum(1).mean():.0f} " \
         f"rows/slot~{np.nanmean(D['n_upd']):.0f} took={time.time()-t:.0f}s"
    print(qc, flush=True)
    with open(f"{OUT}/qc.log", "a") as fh:
        fh.write(qc + "\n")


if __name__ == "__main__":
    days = sys.argv[1:]
    if not days:
        days = [d for d in sorted(os.listdir(BASE)) if d.startswith("2026")]
    for day in days:
        outp = f"{OUT}/feat_{day}.npz"
        if os.path.exists(outp):
            print(f"{day}: exists, skip", flush=True)
            continue
        run_day(day)
