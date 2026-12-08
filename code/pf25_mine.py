#!/usr/bin/env python3
"""pf25_mine.py — mine PF-books25-native signals vs PF mid moves (cents).

Labels (books25 mid): any2 = max(maxup2,maxdn2)>=THR; up2/dn2; any5.
Label validity: every second in fwd window has age_s <= 3 (no gap-snapping).
Gamma control: lift computed per (day, 30s secbin) cell, aggregated weighted.
Regime: quiet = trailing 60s mean |mom1_c| < day median. Suppression 5s per signal.
"""
import numpy as np, pandas as pd, os, sys, json

DATA = os.path.expanduser("~/research_notes/pf25")
DEV = ["20260805","20260812","20260819","20260826","20260902","20260909","20260916",
       "20260923","20260930","20261007","20261021","20261028"]
HOLDOUT = ["20261101","20261102","20261103","20261110","20261120","20261201"]
CUT = 285
SUPPRESS = 5
THRS = [10, 20, 50]
CELL = 30  # seconds


def build(day):
    D = np.load(f"{DATA}/feat_{day}.npz")
    n = int(D["nslots"])
    return {k: D[k][:n, :CUT + 1].astype(np.float32) for k in D.files if k not in ("slot_t0", "nslots")}


def rv60(mom1):
    s = pd.DataFrame(mom1)
    return s.abs().rolling(60, min_periods=10).mean().to_numpy()


def suppress(mask, s=SUPPRESS):
    m = mask.copy()
    last = np.full(mask.shape[0], -10**9, dtype=np.int64)
    for j in range(mask.shape[1]):
        fire = mask[:, j]
        ok = fire & (j - last > s)
        m[:, j] = ok
        last[fire] = j
    return m


def quant(v, q):
    v = v[np.isfinite(v)]
    return float(np.quantile(v, q)) if v.size else np.nan


def cell_stats(sig, lab, regime, thr, valid):
    """per-cell n, hits -> arrays; returns dict cell -> (n, hits)."""
    m = regime & valid & np.isfinite(lab) & sig
    m = suppress(m)
    hit = (lab >= thr) & m
    cells = (np.arange(m.shape[1])[None, :] // CELL) * np.ones_like(m, dtype=np.int64)
    rows = {}
    for c in range(0, m.shape[1] // CELL + 1):
        mc = m & (cells == c)
        nc = int(mc.sum())
        if nc:
            rows[c] = (nc, int((hit & (cells == c)).sum()))
    return rows


def merge_cell(rows_all, day_rows, day_base, thr):
    """rows_all: dict (cell) -> [n_sum, hit_sum]; compute lift vs per-cell base."""
    for c, (n, h) in day_rows.items():
        b = day_base.get(c)
        if b is None or not (b == b) or b <= 0:
            continue
        rows_all.setdefault(c, [0, 0, 0.0])  # n, hits, base_of_n
        rows_all[c][0] += n
        rows_all[c][1] += h
        rows_all[c][2] = b


def agg_lift(rows_all):
    lifts, ws = [], []
    tot_n = tot_h = 0
    for c, (n, h, b) in rows_all.items():
        tot_n += n
        tot_h += h
        lifts.append((h / n) / b)
        ws.append(n)
    if not lifts:
        return 0, np.nan, np.nan, np.nan
    lifts = np.array(lifts)
    ws = np.array(ws)
    wmean = float(np.average(lifts, weights=ws))
    big = ws >= max(5, 0.01 * ws.sum())
    lmin = float(lifts[big].min()) if big.any() else np.nan
    return tot_n, (tot_h / tot_n) if tot_n else np.nan, wmean, lmin


def main():
    days = sys.argv[1:] or (DEV + HOLDOUT)
    rows = []
    perday = {}
    for day in days:
        fp = f"{DATA}/feat_{day}.npz"
        if not os.path.exists(fp):
            print(f"{day}: missing", flush=True)
            continue
        f = build(day)
        age = np.zeros((f["mid_c"].shape[0], CUT + 8), np.float32)
        age[:, :CUT + 1] = f["age_s"]
        ok = age <= 3.0
        v2 = ok[:, 0:CUT + 1] & ok[:, 1:CUT + 2] & ok[:, 2:CUT + 3]
        v5 = v2.copy()
        for k in range(3, 6):
            v5 &= ok[:, k:k + CUT + 1]
        mom1 = f["mom1_c"]
        rv = rv60(mom1)
        day_med = float(np.nanmedian(rv))
        quiet = rv < day_med
        allm = np.ones_like(quiet)

        labs = {"any2": (np.maximum(f["maxup2_c"], f["maxdn2_c"]), v2),
                "up2": (f["maxup2_c"], v2),
                "dn2": (f["maxdn2_c"], v2),
                "any5": (np.maximum(f["maxup5_c"], f["maxdn5_c"]), v5)}

        def cellbase(arr, valid, regime, thr):
            out = {}
            cells = np.arange(arr.shape[1])[None, :] // CELL
            for c in range(arr.shape[1] // CELL + 1):
                m = regime & valid & (cells == c) & np.isfinite(arr)
                if m.sum() >= 200:
                    out[c] = float((arr[m] >= thr).mean())
            return out

        bases = {}
        for thr in THRS:
            for nm, (arr, vv) in labs.items():
                for rnm, rm in (("q", quiet), ("a", allm)):
                    bases[(thr, nm, rnm)] = cellbase(arr, vv, rm, thr)

        spr_med = quant(f["spr_c"], 0.5)
        fs = f["flow_a"] + f["flow_b"]
        fimb = np.where(fs > 0, (f["flow_a"] - f["flow_b"]) / np.maximum(fs, 1), 0.0)
        obi_d2 = f["obi1"] - np.roll(f["obi1"], 2, axis=1)

        sigs = {
            "pf_micro30": np.abs(f["microdev_c"]) >= 0.30,
            "pf_micro45": np.abs(f["microdev_c"]) >= 0.45,
            "pf_micro60": np.abs(f["microdev_c"]) >= 0.60,
            "pf_sprx2": f["spr_c"] >= 2 * spr_med,
            "pf_sprx3": f["spr_c"] >= 3 * spr_med,
            "pf_sprx5": f["spr_c"] >= 5 * spr_med,
            "pf_obiflip": np.abs(obi_d2) >= 0.4,
            "pf_obi_pos": f["obi1"] >= 0.6,
            "pf_obi_neg": f["obi1"] <= -0.6,
            "pf_depl_b": f["d_l1sz_b1"] <= quant(f["d_l1sz_b1"].ravel(), 0.05),
            "pf_depl_a": f["d_l1sz_a1"] <= quant(f["d_l1sz_a1"].ravel(), 0.05),
            "pf_dnear_b": f["d_dnear_b1"] <= quant(f["d_dnear_b1"].ravel(), 0.05),
            "pf_dnear_a": f["d_dnear_a1"] <= quant(f["d_dnear_a1"].ravel(), 0.05),
            "pf_thru_hi": (f["n_thru_a"] + f["n_thru_b"]) >= quant((f["n_thru_a"] + f["n_thru_b"]).ravel(), 0.99),
            "pf_thru_a": f["n_thru_a"] >= quant(f["n_thru_a"].ravel(), 0.99),
            "pf_thru_b": f["n_thru_b"] >= quant(f["n_thru_b"].ravel(), 0.99),
            "pf_upd_hi": f["n_upd"] >= quant(f["n_upd"].ravel(), 0.99),
            "pf_mom1_pos": f["mom1_c"] >= 5,
            "pf_mom1_neg": f["mom1_c"] <= -5,
            "pf_mom5_pos": f["mom5_c"] >= 20,
            "pf_mom5_neg": f["mom5_c"] <= -20,
            "pf_mom5rev_up": f["mom5_c"] <= -20,
            "pf_mom5rev_dn": f["mom5_c"] >= 20,
            "pf_flow_pos": fimb >= 0.5,
            "pf_flow_neg": fimb <= -0.5,
            "pf_sweep_a": (f["d_l1sz_a1"] <= quant(f["d_l1sz_a1"].ravel(), 0.05)) & (f["n_thru_a"] >= 1),
            "pf_sweep_b": (f["d_l1sz_b1"] <= quant(f["d_l1sz_b1"].ravel(), 0.05)) & (f["n_thru_b"] >= 1),
        }

        for nm, sig in sigs.items():
            for thr in THRS:
                for labnm, (arr, vv) in labs.items():
                    line = dict(day=day, sig=nm, thr=thr, lab=labnm)
                    for rnm, rm in (("q", quiet), ("a", allm)):
                        cb = bases[(thr, labnm, rnm)]
                        day_rows = cell_stats(sig, arr, rm, thr, vv)
                        ra = {}
                        merge_cell(ra, day_rows, cb, thr)
                        n, p, lf, lmin = agg_lift(ra)
                        line[f"n_{rnm}"] = n
                        line[f"prec_{rnm}"] = p
                        line[f"lift_{rnm}"] = lf
                        line[f"lmin_{rnm}"] = lmin
                    rows.append(line)
        perday[day] = dict(spr_med=spr_med, rv_med=day_med,
                           base_q={f"{t}_{nm}": np.nanmean(list(bases[(t, nm, 'q')].values()))
                                   for t in THRS for nm, _ in labs.items()})
        print(f"{day} done", flush=True)

    df = pd.DataFrame(rows)
    out = os.path.expanduser("~/research_notes/pf25/pf25_mine.csv")
    df.to_csv(out, index=False)
    with open(os.path.expanduser("~/research_notes/pf25/pf25_perday.json"), "w") as fh:
        json.dump(perday, fh)
    print("saved", out, len(df), "rows")


if __name__ == "__main__":
    main()
