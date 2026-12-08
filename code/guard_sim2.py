"""Maker sim WITH defense-stack guard v2 — adds PF-book tiers T5/T6 on 20261201.
Configs: base / guard_both(CEX T1-4) / guard_sided(CEX) / pf_sided(T5-6) / cex_pf_sided(T1-6).
Real-queue engine (engine2 family). Guard: signed alerts; cancel threatened side(s)+cooldown 5s.
ALERTS = merged npz (stack_alerts_signed + pf_t5/t6) built by pf_alerts_build.py.
"""
import numpy as np, pandas as pd, os, math, time, json
import multiprocessing as mp
import engine, engine2
from engine import G, _cum_eq, _cum_le, ROWCOLS, _skip_row
from engine2 import prep2, simulate2

OUT = engine.OUT
ALERTS = os.path.expanduser("~/trading/research/premove/stack_alerts_merged.npz")
DAY = "20261201"
PM2PERP = 0.55
GUARD_COOL = 5.0

PARAMS = {
    "base": dict(delta=0.04, ladder=2, hs_mult=1.0, theta_bp=5.0, order="base", guard=0, tiers=()),
    "guard_both": dict(delta=0.04, ladder=2, hs_mult=1.0, theta_bp=5.0, order="base", guard=1, tiers=(1, 2, 3, 4)),
    "guard_sided": dict(delta=0.04, ladder=2, hs_mult=1.0, theta_bp=5.0, order="base", guard=2, tiers=(1, 2, 3, 4)),
    "pf_sided": dict(delta=0.04, ladder=2, hs_mult=1.0, theta_bp=5.0, order="base", guard=2, tiers=(5, 6)),
    "pf_both": dict(delta=0.04, ladder=2, hs_mult=1.0, theta_bp=5.0, order="base", guard=1, tiers=(5, 6)),
    "cex_pf_sided": dict(delta=0.04, ladder=2, hs_mult=1.0, theta_bp=5.0, order="base", guard=2, tiers=(1, 2, 3, 4, 5, 6)),
}

def slot_guard_masks(st, Z, day, tiers=(1, 2, 3, 4)):
    n = 302
    t0 = float(Z[f"{day}_t0"][0])
    events = []
    for k in tiers:
        ab = Z[f"{day}_t{k}_ab"]; sg = Z[f"{day}_t{k}_sg"]
        secs = np.floor(t0 + ab.astype(np.float64)*0.1 - PM2PERP - st).astype(int)
        for s, g in zip(secs, sg):
            events.append((int(s), int(k), int(g)))
    events.sort()  # by sec, then tier
    last_t = np.full(n, -10**9, dtype=np.float64)
    last_g = np.zeros(n, np.int8)
    for s, k, g in events:
        lo, hi = max(0, s+1), min(n-1, s+5)  # active for seconds (s, s+5]
        if lo > hi: continue
        upd = np.arange(lo, hi+1)
        m = s > last_t[upd]
        last_t[upd[m]] = s; last_g[upd[m]] = g
    g_any = last_t > -1e9
    g_sign = np.where(g_any, last_g, 0).astype(np.int8)
    return g_any, g_sign

def simulate2g(Sl, day, P, bh, collect):
    """simulate2 + guard layer. Copies engine2.simulate2 with minimal hooks."""
    guard = P.get("guard", 0)
    if guard:
        g_any = Sl["g_any"]; g_sign = Sl["g_sign"]
    st = Sl["st"]
    delta = P["delta"]; ladder = P["ladder"]; hs_mult = P["hs_mult"]
    theta = P["theta_bp"] * 1e-4
    worst = P["order"] == "worst"; v6 = P.get("v6", 0)
    settle = Sl["settle"]; fair = Sl["fair"]; skew_obi = Sl["skew_obi"]
    obi = Sl["obi"]; r1 = Sl["r1"]; mid_ff = Sl["mid_ff"]
    S_sell = Sl["S_sell"]; S_buy = Sl["S_buy"]
    ev_rel = Sl["ev_rel"]; ev_k = Sl["ev_k"]; ev_ref = Sl["ev_ref"]
    ev_ubc = Sl["ev_ubc"]; ev_uac = Sl["ev_uac"]; ev_ubs = Sl["ev_ubs"]; ev_uas = Sl["ev_uas"]
    ub_c_s = Sl["ub_c"]; ua_c_s = Sl["ua_c"]
    fee_tbl = G["fee"]
    spr_open = float(ua_c_s[0] - ub_c_s[0]) if (ua_c_s[0] == ua_c_s[0] and ub_c_s[0] == ub_c_s[0]) else np.nan
    legs = {"B": [], "A": []}; grave = {"B": [], "A": []}
    pend = []; pend_side = {"B": False, "A": False}; cool = {"B": -1e18, "A": -1e18}
    cash = 0.0; net = 0.0; t_cash = 0.0; t_net = 0.0
    n_events = 0; n_quotes = 0; sh_maker = 0.0; sh_taker = 0.0; n_taker = 0
    mo_sum = 0.0; mo_sh = 0.0; max_abs_net = 0.0
    n_guard = 0
    fills = [] if collect else None
    INF = 10 ** 9
    def book(side, lvl, inc, s):
        nonlocal cash, net, n_events, sh_maker, mo_sum, mo_sh, max_abs_net
        px = lvl[0] / 100.0; sgn = 1.0 if side == "B" else -1.0
        cash -= sgn * inc * px; net += sgn * inc
        mo = (mid_ff[min(s + 60, 301)] - px) * sgn
        mo_sum += mo * inc; mo_sh += inc
        n_events += 1; sh_maker += inc
        if abs(net) > max_abs_net: max_abs_net = abs(net)
        if collect: fills.append((st, s, sgn, px, inc, mo, float(fair[s])))
    def account_bucket(s):
        for side in ("B", "A"):
            S = S_sell if side == "B" else S_buy
            for lvl in legs[side] + grave[side]:
                if lvl[1] == 2: continue
                if s < lvl[3] or s > lvl[4] or lvl[6] >= lvl[5]: continue
                if lvl[8] == 0: v = _cum_eq(S, lvl[0], s, s + 1)
                elif lvl[8] == 1: v = _cum_le(S, lvl[0], s, s + 1, True)
                else: v = _cum_le(S, lvl[0], s, s + 1, False)
                if v <= 0: continue
                lvl[7] += v
                tgt = min(lvl[5], max(0.0, lvl[7] - lvl[2]))
                if tgt > lvl[6] + 1e-9: book(side, lvl, tgt - lvl[6], s)
        for side in ("B", "A"):
            if grave[side]: grave[side] = [l for l in grave[side] if l[4] >= s]
    def kill(side, eff):
        end = int(math.floor(eff)) + (1 if worst else 0)
        for lvl in legs[side]:
            lvl[4] = min(lvl[4], end); grave[side].append(lvl)
        legs[side] = []
    def kill_all(end):
        for side in ("B", "A"):
            for lvl in legs[side]:
                lvl[4] = min(lvl[4], end); grave[side].append(lvl)
            legs[side] = []
    def place(side, i, p0, size, eff, had_old):
        nonlocal n_quotes
        start = int(math.floor(eff)) + ((2 if worst else 1) if had_old else (1 if worst else 0))
        k_i = min(max(ev_k[i], 0), 301)
        new = []
        for j in range(ladder):
            p = p0 - j if side == "B" else p0 + j
            if p < 1 or p > 99: continue
            if side == "B":
                bc = ev_ubc[i]
                if np.isnan(bc): stt, Q, cm = 2, 0.0, 0
                elif p > bc: stt, Q, cm = 0, 0.0, 1
                elif p == bc: stt, Q, cm = 1, float(ev_ubs[i]), 0
                else: stt, Q, cm = 2, 0.0, 0
            else:
                ac = ev_uac[i]
                if np.isnan(ac): stt, Q, cm = 2, 0.0, 0
                elif p < ac: stt, Q, cm = 0, 0.0, 2
                elif p == ac: stt, Q, cm = 1, float(ev_uas[i]), 0
                else: stt, Q, cm = 2, 0.0, 2
            new.append([p, stt, Q, start, INF, size, 0.0, 0.0, cm])
        legs[side] = new
        if new: n_quotes += 1
    def sched_cancel(side, rel_i, danger=False):
        if legs[side] and not pend_side[side]:
            pend.append([rel_i + delta, side, 0, 0, 0.0]); pend_side[side] = True
            if danger: cool[side] = rel_i + delta + 3.0
    def sched_replace(side, rel_i, p0, size):
        if not pend_side[side]:
            pend.append([rel_i + delta, side, 1, p0, size]); pend_side[side] = True
    sec = 0; theta_seen = -1; flattened = False; last_key = None
    n_ev = len(ev_rel); i = 0
    qend = 15.0 if v6 else 290.0
    while i < n_ev:
        rel_i = ev_rel[i]; k_i = int(ev_k[i])
        if k_i > 301: k_i = 301
        if pend:
            pend.sort(key=lambda x: x[0]); rest = []
            for pd_ in pend:
                eff, side, kind, p0, size = pd_
                if eff <= rel_i:
                    had = bool(legs[side]); kill(side, eff)
                    if kind == 1: place(side, i, p0, size, eff, had)
                    pend_side[side] = False
                else: rest.append(pd_)
            pend = rest
        while sec < k_i and sec <= 300:
            account_bucket(sec); sec += 1
            if sec <= 289 and sec != theta_seen:
                theta_seen = sec
                rv = r1[sec]
                if rv == rv and abs(rv) > theta:
                    sched_cancel("B", rel_i, True); sched_cancel("A", rel_i, True)
                if guard and g_any[sec]:
                    n_guard += 1
                    if guard == 1:
                        for side in ("B", "A"):
                            sched_cancel(side, rel_i, True); cool[side] = rel_i + delta + GUARD_COOL
                    else:
                        sg = g_sign[sec]
                        side = "A" if sg > 0 else "B"
                        sched_cancel(side, rel_i, True); cool[side] = rel_i + delta + GUARD_COOL
        if k_i <= 289 and rel_i < qend:
            for side in ("B", "A"):
                bc = ev_ubc[i] if side == "B" else ev_uac[i]
                if np.isnan(bc): continue
                for lvl in legs[side]:
                    if lvl[1] != 2: continue
                    if side == "B":
                        if bc == lvl[0]: lvl[1], lvl[2], lvl[3], lvl[7] = 1, float(ev_ubs[i]), k_i, 0.0
                        elif bc < lvl[0]:
                            lvl[1], lvl[2] = 3, DEEP_Q300(); S = S_sell
                            lvl[7] = _cum_eq(S, lvl[0], lvl[3], k_i)
                            tgt = min(lvl[5], max(0.0, lvl[7] - lvl[2]))
                            if tgt > lvl[6] + 1e-9: book(side, lvl, tgt - lvl[6], k_i)
                    else:
                        if bc == lvl[0]: lvl[1], lvl[2], lvl[3], lvl[7] = 1, float(ev_uas[i]), k_i, 0.0
                        elif bc > lvl[0]:
                            lvl[1], lvl[2] = 3, DEEP_Q300(); S = S_buy
                            lvl[7] = _cum_le(S, lvl[0], lvl[3], k_i, False)
                            tgt = min(lvl[5], max(0.0, lvl[7] - lvl[2]))
                            if tgt > lvl[6] + 1e-9: book(side, lvl, tgt - lvl[6], k_i)
            ri = ev_ref[i]
            if ri >= 0:
                if ev_ubc[i] - ev_ubc[ri] <= -2: sched_cancel("B", rel_i, True)
                if ev_uac[i] - ev_uac[ri] >= 2: sched_cancel("A", rel_i, True)
            gate = 1 if obi[min(k_i, 301)] > 0.8 else (-1 if obi[min(k_i, 301)] < -0.8 else 0)
            state_key = (k_i, net, gate, rel_i >= cool["B"], rel_i >= cool["A"])
            if k_i >= 0 and fair[k_i] == fair[k_i] and state_key != last_key:
                last_key = state_key
                inv = 0.0
                if net != 0:
                    inv = -0.5 * bh * math.copysign(1.0, net) * (min(abs(net), 10.0) / 10.0) ** 0.25
                reduce = "A" if net > 0 else ("B" if net < 0 else None)
                allowed = {"B", "A"}
                if k_i > 240: allowed = {"A"} if net > 0 else ({"B"} if net < 0 else set())
                if obi[k_i] > 0.8: allowed &= {"B"}
                elif obi[k_i] < -0.8: allowed &= {"A"}
                if net >= engine.NET_CAP: allowed.discard("B")
                if net <= -engine.NET_CAP: allowed.discard("A")
                for side in ("B", "A"):
                    if rel_i < cool[side]: allowed.discard(side)
                for side in ("B", "A"):
                    if side not in allowed and legs[side] and not pend_side[side]:
                        sched_cancel(side, rel_i)
                hs = bh * hs_mult
                for side in ("B", "A"):
                    if side not in allowed or pend_side[side]: continue
                    cen = fair[k_i] + skew_obi[k_i] + (0.0 if side == "reduce" else inv)
                    p0f = cen - hs if side == "B" else cen + hs
                    p0 = int(math.floor(p0f * 100 + 0.5))
                    cur = legs[side][0][0] if legs[side] else None
                    if cur != p0: sched_replace(side, rel_i, p0, 10.0)
        if v6 and not flattened and rel_i >= 15.0:
            while sec <= 14: account_bucket(sec); sec += 1
            kill_all(14)
            if v6 == 1: flatten(i)
            flattened = True; break
        i += 1
    while sec <= 289: account_bucket(sec); sec += 1
    if v6 and not flattened:
        kill_all(14)
        if v6 == 1 and n_ev: flatten(n_ev - 1)
    else: kill_all(289)
    pnl = cash + net * settle
    row = dict(zip(ROWCOLS, [st, day, "", bh, Sl["sa"], Sl["K"], settle, Sl["ssrc"],
                             Sl["settle_grid"], Sl["settle_alt"], cash, net, pnl,
                             0.0, 0.0, sh_maker, sh_taker, n_events,
                             n_quotes, n_taker, mo_sum, mo_sh, max_abs_net, 0.0]))
    row["spr_open"] = spr_open
    row["hour"] = int((st % 86400) // 3600)
    row["n_guard"] = n_guard
    return row, fills

def DEEP_Q300(): return 300.0

def _task(st):
    B, F, bs, fs = _DAY["B"], _DAY["F"], _DAY["bsl"].get(st), _DAY["fsl"].get(st, (0, 0))
    if bs is None: return st, None, "no_bbo"
    Sl, reason, spr, sa = prep2(st, B, bs, F, fs, G["mkt"])
    if Sl is None: return st, None, reason
    bh = _DAY["spr_prev"].get(st - 300, np.nan)
    bh = 0.02 if (isinstance(bh, float) and np.isnan(bh)) else min(max(bh, 0.01), 0.05)
    Z = _DAY["Z"]
    out = {}
    for name, P in PARAMS.items():
        Sl2 = dict(Sl)
        if P["guard"]:
            Sl2["g_any"], Sl2["g_sign"] = slot_guard_masks(st, Z, DAY, P["tiers"])
        r, fills = simulate2g(Sl2, DAY, P, bh, True)
        out[name] = (r, fills)
    return st, out, ""

_DAY = {}
def init_day():
    B, F = engine.load_day(DAY)
    _DAY["B"], _DAY["F"] = B, F
    _DAY["bsl"] = engine.slices_of(B["st"]); _DAY["fsl"] = engine.slices_of(F["st"])
    za = np.load(ALERTS)
    _DAY["Z"] = {k: za[k] for k in za.files}  # eager: NpzFile is lazy, breaks after fork
    _DAY["spr_prev"] = {}
    spr = {}
    for st, bs in _DAY["bsl"].items():
        rel = (B["ts"][bs[0]:bs[1]] - st * 1_000_000) / 1e6
        if len(rel) == 0: continue
        ub = B["ub"][bs[0]:bs[1]]; ua = B["ua"][bs[0]:bs[1]]
        spr[st] = float(np.nanmedian(np.rint((ua - ub) * 100) / 100))
    _DAY["spr_prev"] = spr

def worker(st):
    return _task(st)

def main():
    t0 = time.time()
    engine.init_globals()
    G["mkt"] = engine.build_markets()
    G["thr"] = engine.build_sig_thresholds()
    G["fee"] = engine.build_fee_table([DAY])
    init_day()
    all_st = sorted(_DAY["bsl"])
    print(f"slots: {len(all_st)}", flush=True)
    ctx = mp.get_context("fork")
    acc = {k: [] for k in PARAMS}
    fills_acc = {k: [] for k in PARAMS}
    done = 0
    with ctx.Pool(8) as pool:
        for st, out, reason in pool.imap_unordered(worker, all_st):
            done += 1
            if out is None: continue
            for name, (r, fl) in out.items():
                acc[name].append(r); fills_acc[name].extend(fl)
            if done % 48 == 0: print(f"{done}/{len(all_st)} {time.time()-t0:.0f}s", flush=True)
    R = {}
    for name in PARAMS:
        df = pd.DataFrame(acc[name])
        tr = df[df["skip"] == ""] if "skip" in df else df
        fills = pd.DataFrame(fills_acc[name], columns=["st","k","sgn","px","sh","mo","fair"])
        stl = tr.set_index("st")["settle"]
        fills["settle"] = fills["st"].map(stl)
        fills["capture"] = fills["sgn"]*(fills["fair"]-fills["px"])*fills["sh"]
        fills["mo_pnl"] = fills["mo"]*fills["sh"]
        fills["settle_pnl"] = fills["sgn"]*(fills["settle"]-fills["px"])*fills["sh"]
        sh = fills["sh"].sum()
        R[name] = {
            "slots": int(len(df)), "slots_traded": int(len(tr)),
            "pnl_total": round(float(tr["pnl"].sum()), 1),
            "pnl_per_slot": round(float(tr["pnl"].sum()) / max(len(tr), 1), 3),
            "c_per_share": round(float(tr["pnl"].sum() / max(sh, 1) * 100), 3),
            "shares": round(float(sh), 0),
            "maker_sh": round(float(tr["sh_maker"].sum()), 0),
            "n_events": int(tr["n_events"].sum()),
            "n_guard_events": int(tr["n_guard"].sum()),
            "capture_cps": round(float(fills["capture"].sum() / max(sh, 1) * 100), 3),
            "adv_cps": round(float((fills["mo_pnl"]-fills["capture"]).sum() / max(sh, 1) * 100), 3),
            "late_cps": round(float((fills["settle_pnl"]-fills["mo_pnl"]).sum() / max(sh, 1) * 100), 3),
        }
        fills.to_parquet(os.path.expanduser(f"~/trading/research/premove/guardsim2_fills_{name}.parquet"))
    with open(os.path.expanduser("~/trading/research/premove/guard_sim2_20261201.json"), "w") as f:
        json.dump(R, f, indent=1)
    print(json.dumps(R, indent=1), flush=True)
    print("done %.0fs" % (time.time() - t0), flush=True)

if __name__ == "__main__":
    main()
