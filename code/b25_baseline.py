"""books25 Up-token L1 drain: event vs random-time baseline."""
import pandas as pd, numpy as np, os, glob

OUT = os.path.expanduser("~/trading/research/premove")
DAY = "20261201"
ARC = "/Volumes/ARCHIVE/scratch"
ev = pd.read_pickle(f"{OUT}/events_btc5m_20261201_thr12.pkl")
BINS = np.arange(-40, 21); OFF = {t: i for i, t in enumerate(BINS)}

def arr(r, c):
    v = r.get(c)
    if v is None or np.isscalar(v): return None
    a = np.array(v, dtype="float64")
    return a if a.ndim == 1 else None

# events: up-token move-side L1 = up_ask for up moves, up_bid for down moves
ev_drain = []
for _, r in ev.iterrows():
    a1 = arr(r, "b25_up_ask1sz"); b1 = arr(r, "b25_up_bid1sz")
    if a1 is None or np.isnan(a1[OFF[-40]]): continue
    side = a1 if r["dir"] > 0 else b1
    if side[OFF[-40]] > 0:
        ev_drain.append((side[OFF[-40]] - side[OFF[-1]]) / side[OFF[-40]])
ev_drain = np.array(ev_drain)

# baseline: random times, same slot-age filter, random direction
rng = np.random.default_rng(11)
T0D = 1796083200.0
TA, TB = T0D + 3*3600, T0D + 10*3600
base_drain = []
tries = 0
while len(base_drain) < 250 and tries < 2000:
    tries += 1
    tb = rng.uniform(TA+30, TB-30)
    sl = int(np.floor(tb/300)*300); age = tb-sl
    if not (10 <= age <= 295): continue
    f = f"{ARC}/queue_race/trackB/books25/{DAY}/{sl}.parquet"
    if not os.path.exists(f): continue
    b = pd.read_parquet(f, columns=["timestamp_us","outcome","bid_size_0","ask_size_0"])
    b = b[b.outcome=="Up"]
    if len(b) < 50: continue
    bts = b.timestamp_us.to_numpy(dtype="float64")/1e6
    bs = pd.to_numeric(b.bid_size_0, errors="coerce").to_numpy()
    aS = pd.to_numeric(b.ask_size_0, errors="coerce").to_numpy()
    i0 = np.searchsorted(bts, tb-2.0, side="right")-1
    i1 = np.searchsorted(bts, tb-0.05, side="right")-1
    if i0 < 0 or i1 <= i0: continue
    side = aS if rng.random() < 0.5 else bs
    if np.isnan(side[i0]) or side[i0] <= 0: continue
    base_drain.append((side[i0]-side[i1])/side[i0])
base_drain = np.array(base_drain)

print(f"books25 Up-token move-side L1 drain in [-2s,-0.05s]:")
print(f"  event : P(>10%)={(ev_drain>0.10).mean():.3f} P(>30%)={(ev_drain>0.30).mean():.3f} median={np.median(ev_drain):+.3f} n={len(ev_drain)}")
print(f"  base  : P(>10%)={(base_drain>0.10).mean():.3f} P(>30%)={(base_drain>0.30).mean():.3f} median={np.median(base_drain):+.3f} n={len(base_drain)}")
d = []
for _ in range(2000):
    e = rng.choice(ev_drain, len(ev_drain), replace=True)
    b = rng.choice(base_drain, len(base_drain), replace=True)
    d.append((e>0.10).mean()-(b>0.10).mean())
print(f"  diff P(>10%): {(ev_drain>0.10).mean()-(base_drain>0.10).mean():+.3f} CI95=[{np.percentile(d,2.5):+.3f},{np.percentile(d,97.5):+.3f}]")
