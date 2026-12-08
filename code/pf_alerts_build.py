#!/usr/bin/env python3
"""pf_alerts_build.py — build merged alert npz for guard_sim2: CEX stack T1-4 + PF tiers T5/T6.

T5 = pf_sprx5 (PF spread >= 5x day median). sign = sign(obi1) -> sign(mom5) -> sign(mom1).
T6 = pf_sprx3 | (|mom5_c| >= 20). sprx3 sign = sign(obi1)->sign(mom5); mom5 sign = sign(mom5).
Bins: perp-clock 100ms ordinals ab = round((pm_sec - PM2PERP - t0)/0.1), same convention as stack.
Suppression 5s per tier, first-fired sign wins (mirrors alerts_dump_signed).
"""
import numpy as np, os, sys

DATA = os.path.expanduser("~/research_notes/pf25")
SRC = os.path.expanduser("~/research_notes/premove_20261201/stack_alerts_signed.npz")
OUT = os.path.expanduser("~/research_notes/pf25/stack_alerts_merged.npz")
DAY = "20261201"
PM2PERP = 0.55
SUP = 5  # seconds


def quant(v, q):
    v = v[np.isfinite(v)]
    return float(np.quantile(v, q)) if v.size else np.nan


def main():
    D = np.load(f"{DATA}/feat_{DAY}.npz")
    n = int(D["nslots"])
    f = {k: D[k][:n] for k in D.files if k not in ("slot_t0", "nslots")}
    t0s = D["slot_t0"][:n].astype(np.float64)
    Z = np.load(SRC)
    t0 = float(Z[f"{DAY}_t0"][0])

    spr_med = quant(f["spr_c"].ravel(), 0.5)
    obi = f["obi1"]; mom5 = f["mom5_c"]; mom1 = f["mom1_c"]

    def sgn3(i, j, k):
        s = np.sign(obi)
        s = np.where(s == 0, np.sign(mom5), s)
        s = np.where(s == 0, np.sign(mom1), s)
        return s

    s5 = np.where(f["spr_c"] >= 5 * spr_med, sgn3(obi, mom5, mom1), 0)
    spr3 = np.where(f["spr_c"] >= 3 * spr_med, np.where(np.sign(obi) != 0, np.sign(obi), np.sign(mom5)), 0)
    mom_al = np.where(np.abs(mom5) >= 20, np.sign(mom5), 0)
    s6 = np.where(spr3 != 0, spr3, mom_al)

    out = {k: Z[k] for k in Z.files}
    for tier, S in ((5, s5), (6, s6)):
        ab_all = []; sg_all = []
        for i in range(n):
            row = S[i]
            fired = np.nonzero(row != 0)[0]
            if fired.size == 0:
                continue
            last = -10**9
            for sec in fired:
                if sec - last <= SUP:
                    continue
                last = sec
                pm = t0s[i] + sec
                perp = pm - PM2PERP
                ab = int(round((perp - t0) / 0.1))
                ab_all.append(ab)
                sg_all.append(int(row[sec]))
        ab = np.array(ab_all, np.int64)
        sg = np.array(sg_all, np.int8)
        order = np.argsort(ab, kind="stable")
        out[f"{DAY}_t{tier}_ab"] = ab[order]
        out[f"{DAY}_t{tier}_sg"] = sg[order]
        uab = np.unique(ab)
        print(f"T{tier}: raw={len(ab)} uniq_bins={len(uab)} daysigns={np.unique(sg)}")
    np.savez_compressed(OUT, **out)
    print("saved", OUT)


if __name__ == "__main__":
    main()
