from review_lib import *
import review_ref, gc
N, B = size(2048, 2048)
t0 = time.time()
def how(way, n): return {k: np.full(n, way[k], int if k in m.WHOLE else float) for k in m.WAY}
z = draws(N)
print(f"{N} units, seeds {BASE}+i, alpha 0. 'kept 1': the study's point, tested on one kept example. 'kept many': the same improvement tested without that sampling noise")
for world, name in ((m.CHANGING, "changing, error 1-192"), (m.STAYS, "lasting, error after 192")):
    pick = (lambda q, l=0: q["wrong"][:, :, l].mean((1, 2))) if world == m.CHANGING else (lambda q, l=0: q["wrong"][:, -1, l].mean(1))
    q = lives(z, m.way(world=world, beta=0.)); none = pick(q); none_any = pick(q, 3)
    print(name, "none:", f"{none.mean():.4f}")
    for b in (.5, 2., 4., 8.):
        row = {}
        for label, points, twist in (("kept 1", m.OWN, None), ("kept many", m.OWN, "many kept"), ("count (eager)", m.EAGER, None)):
            q = review_ref.lives(z, how(m.way(world=world, beta=b, points=points), N), None, twist)
            last = q["p"][:, -1]
            row[label] = f"it - none {mean(pick(q)-none)}, stuck at a place {(last[:, :3].max(1) > .6).mean():.3f}"
            del q
        gc.collect()
        print(f"  beta {b:g}: "+"  |  ".join(f"{k}: {v}" for k, v in row.items()))
print(round(time.time()-t0, 1), "s")
