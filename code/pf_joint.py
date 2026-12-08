#!/usr/bin/env python3
"""pf_joint.py — co-fire / incremental analysis of PF tiers (T5/T6) vs CEX stack (T1-4) on 20261201.

All times -> perp-clock seconds. Coverage: PF alert 'covered' if any CEX alert within +-10s.
Incremental precision: uncovered PF alerts vs PF-mid labels (any2 >= thr), per-cell base lift.
Sign agreement on near-coincident alerts.
"""
import numpy as np, os

DATA = os.path.expanduser("~/research_notes/pf25")
DAY = "20261201"
PM2PERP = 0.55
WIN = 10.0


def main():
    Z = np.load(f"{DATA}/stack_alerts_merged.npz")
    t0 = float(Z[f"{DAY}_t0"][0])
    D = np.load(f"{DATA}/feat_{DAY}.npz")
    n = int(D["nslots"])
    f = {k: D[k][:n] for k in D.files if k not in ("slot_t0", "nslots")}
    t0s = D["slot_t0"][:n]

    def secs_of(k):
        ab = Z[f"{DAY}_t{k}_ab"]
        return t0 + ab.astype(np.float64) * 0.1, Z[f"{DAY}_t{k}_sg"]

    cex = []
    for k in (1, 2, 3, 4):
        s, g = secs_of(k)
        cex.append(np.column_stack([s, g, np.full(len(s), k)]))
    C = np.vstack(cex)
    C = C[np.argsort(C[:, 0])]

    # PF labels indexed by perp-second -> slot/sec
    # slot of perp time t: find slot with t0s[i] <= t+0.55 < t0s[i]+300
    any2 = np.maximum(f["maxup2_c"], f["maxdn2_c"])
    spr_med = np.nanmedian(f["spr_c"])
    rv = np.abs(f["mom1_c"])
    # quiet per day-median of trailing 60s mean |mom1|
    import pandas as pd
    quiet = (pd.DataFrame(f["mom1_c"]).abs().rolling(60, min_periods=10).mean().to_numpy()
             < np.nanmedian(pd.DataFrame(f["mom1_c"]).abs().rolling(60, min_periods=10).mean().to_numpy()))

    def pf_label(perp_t):
        pm = perp_t + PM2PERP
        # slot search
        i = np.searchsorted(t0s, pm) - 1
        if i < 0 or i >= n:
            return None
        sec = int(pm - t0s[i])
        if sec < 0 or sec > 285:
            return None
        return i, sec

    for k in (5, 6):
        s, g = secs_of(k)
        covered = np.zeros(len(s), bool)
        nearest_sign = np.zeros(len(s))
        for j, t in enumerate(s):
            m = np.abs(C[:, 0] - t) <= WIN
            covered[j] = m.any()
            if covered[j]:
                nearest_sign[j] = C[m, 1][np.argmin(np.abs(C[m, 0] - t))]
        agree = (nearest_sign == g) & covered
        print(f"T{k}: alerts={len(s)} covered_by_cex(+/-{WIN:.0f}s)={covered.mean()*100:.1f}% "
              f"sign_agree(of covered)={agree.sum()/max(covered.sum(),1)*100:.1f}%")
        for cov_flag, nm in ((False, "UNCOVERED"), (True, "covered")):
            idx = np.where(covered == cov_flag)[0]
            hits = {t: [] for t in (10, 20)}
            cells = {}
            for j in idx:
                r = pf_label(s[j])
                if r is None:
                    continue
                i, sec = r
                lab = any2[i, sec]
                if not np.isfinite(lab):
                    continue
                c = sec // 30
                for t in (10, 20):
                    hits[t].append(lab >= t)
                q = 1 if quiet[i, sec] else 0
                cells.setdefault((q, c), [0, 0])
                cells[(q, c)][0] += 1
                cells[(q, c)][1] += lab >= 10
            for t in (10, 20):
                if hits[t]:
                    print(f"  T{k} {nm}: n={len(hits[t])} prec{ t }={np.mean(hits[t])*100:.1f}%")
            # quiet-cell base for lift
            lifts = []
            for (q, c), (nn, hh) in cells.items():
                if q != 1 or nn < 3:
                    continue
                m = quiet[:, c * 30:(c + 1) * 30] & np.isfinite(any2[:, c * 30:(c + 1) * 30])
                base_m = m.sum()
                if base_m < 100:
                    continue
                base = (any2[:, c * 30:(c + 1) * 30][m] >= 10).mean()
                if base > 0:
                    lifts.append(((hh / nn) / base, nn))
            if lifts:
                L = np.array([x[0] for x in lifts]); W = np.array([x[1] for x in lifts])
                print(f"  T{k} {nm}: quiet-cell lift10 wmean={np.average(L, weights=W):.2f} "
                      f"cells={len(L)} n={int(W.sum())}")

    # reverse: CEX alerts covered by PF T5+T6
    pft = np.concatenate([secs_of(5)[0], secs_of(6)[0]])
    cov = 0
    for t in C[:, 0]:
        if np.any(np.abs(pft - t) <= WIN):
            cov += 1
    print(f"CEX T1-4 alerts covered by PF T5/6: {cov}/{len(C)} = {cov/len(C)*100:.1f}%")
    print(f"(CEX total {len(C)}, PF T5 {len(secs_of(5)[0])}, T6 {len(secs_of(6)[0])})")


if __name__ == "__main__":
    main()
