from review_lib import *
import gc
N, B = size(4096, 2048)
t0 = time.time()
ways = {}
for b in ("0.25", "0.5", "1", "2", "4"):
    ways["own "+b] = m.way(world=m.CHANGING, beta=float(b))
    ways["eager "+b] = m.way(world=m.CHANGING, beta=float(b), points=m.EAGER)
ways["plain 0.5"] = m.way(world=m.CHANGING, points=m.PLAIN)
ways["constant 0.5"] = m.way(world=m.CHANGING, points=m.CONSTANT)
ways["off"] = m.way(world=m.CHANGING, beta=0.)
out = {k: [] for k in ways}
for s in range(0, N, B):
    z = draws(B, s)
    for k, w in ways.items():
        q = lives(z, w)
        assert q["alive"].all()
        er = q["wrong"].mean((1, 3))                      # [unit, learner]: mean over 1-192 and over L, R
        out[k].append(np.column_stack([er[:, 0], er[:, 3], er[:, 2], (q["g"] < 3).sum(1), (q["g"] == 2).sum(1), q["point"].sum(1)]))
        del q
    gc.collect()
out = {k: np.concatenate(v) for k, v in out.items()}
off = out["off"][:, 0]
print(f"{N} units, seeds {BASE}+i; changing world, alpha 0; error 1-192 (mean of L and R)")
print(f"{'':14s} {'error':>8s} {'none - it':>22s} {'where: anywhere - it':>22s} {'left/right: mirror - it':>24s} {'looks':>7s} {'coins':>6s} {'points':>7s}")
for k, v in out.items():
    print(f"{k:14s} {v[:,0].mean():.5f} {mean(off-v[:,0]):>22s} {mean(v[:,1]-v[:,0]):>22s} {mean(v[:,2]-v[:,0]):>24s} {v[:,3].mean():7.1f} {v[:,4].mean():6.1f} {v[:,5].mean():7.2f}")
print("D8-like differences, count - own, same strength:")
for b in ("0.25", "0.5", "1", "2", "4"):
    a, c = out["own "+b], out["eager "+b]
    print(f"  beta {b:5s} total {mean(c[:,0]-a[:,0])}   where only (own's gain over anywhere - count's gain over anywhere) {mean((a[:,1]-a[:,0])-(c[:,1]-c[:,0]))}")
a = out["own 0.5"]
for k in ("plain 0.5", "constant 0.5", "eager 1", "eager 2"):
    c = out[k]; print(f"  {k} - own 0.5: total {mean(c[:,0]-a[:,0])}")
print(f"  eager 1 - own 1: see above; best own vs best eager: own", min((out['own '+b][:,0].mean(), b) for b in ("0.25","0.5","1","2","4")), "eager", min((out['eager '+b][:,0].mean(), b) for b in ("0.25","0.5","1","2","4")))
print(round(time.time()-t0, 1), "s")
