from review_lib import *
import review_ref, gc
N, B = size(4096, 2048)
t0 = time.time()
def how(way, n): return {k: np.full(n, way[k], int if k in m.WHOLE else float) for k in m.WAY}
W = lambda beta, points=m.OWN, alpha=0.: m.way(world=m.CHANGING, beta=beta, points=points, alpha=alpha)
ways = {}
for b in (2., 8.):
    ways[f"own {b:g}"] = (W(b), None)
    ways[f"random sign {b:g}"] = (W(b, m.RANDOM), None)
    ways[f"shuffled {b:g}"] = (W(b), "shuffled")
    ways[f"constant {b:g}"] = (W(b, m.CONSTANT), None)
    ways[f"eager {b:g}"] = (W(b, m.EAGER), None)
    ways[f"expected {b:g}"] = (W(b), "expected")
ways["off"] = (W(0.), None)
rng = np.random.default_rng(701)
out = {k: [] for k in ways}
for s in range(0, N, B):
    z = draws(B, s)
    for k, (w, twist) in ways.items():
        q = review_ref.lives(z, how(w, B), None, twist, rng)
        assert q["alive"].all()
        if k == "own 2" and s == 0:                                  # my copy without a twist is the project's reference
            r = lives(z, w); assert np.array_equal(r["g"], q["g"]) and np.array_equal(r["p"], q["p"])
        last = q["p"][:, -1]
        er = q["wrong"][:, :, 0].mean((1, 2))
        out[k].append(np.column_stack([last.max(1) > .6, last[:, :3].max(1) > .6, last[:, 3] > .6, last[:, 2] > .6, er, (q["g"] < 3).sum(1), q["point"].sum(1)/np.maximum(1, (q["g"] < 3).sum(1))]).astype(float))
        del q
    gc.collect()
out = {k: np.concatenate(v) for k, v in out.items()}
print(f"{N} units, seeds {BASE}+i; changing world, alpha 0. Share of lives that end above 60%")
print(f"{'':16s} {'one of four':>11s} {'one of three':>12s} {'no look':>8s} {'coins':>7s} {'error':>8s} {'looks':>7s} {'point/look':>10s}")
for k, v in out.items():
    print(f"{k:16s} {v[:,0].mean():11.3f} {v[:,1].mean():12.3f} {v[:,2].mean():8.3f} {v[:,3].mean():7.3f} {v[:,4].mean():8.4f} {v[:,5].mean():7.1f} {v[:,6].mean():10.4f}")
for b in ("2", "8"):
    a = out["own "+b]
    for k in ("random sign ", "shuffled ", "constant ", "eager ", "expected "):
        c = out[k+b]
        print(f"  {k+b:15s} - own: one of four (D6) {mean(c[:,0]-a[:,0])}, one of three (D9) {mean(c[:,1]-a[:,1])}, error {mean(c[:,4]-a[:,4])}, error - none {mean(c[:,4]-out['off'][:,4])}")
print(round(time.time()-t0, 1), "s")
