from review_lib import *
import review_ref, gc
N, B = size(4096, 2048)
t0 = time.time()
def how(way, n): return {k: np.full(n, way[k], int if k in m.WHOLE else float) for k in m.WAY}
names = ("self", "borrowed", "mirror", "anywhere", "not noise", "best")
ways = {"on": m.way(world=m.TURNING, q=1/16), "off": m.way(world=m.TURNING, q=1/16, beta=0.), "on, never turns": m.way(world=m.TURNING, q=0.), "off, never turns": m.way(world=m.TURNING, q=0., beta=0.),
        "on, fades": m.way(world=m.TURNING, q=1/16, alpha=.01), "on, beta 2": m.way(world=m.TURNING, q=1/16, beta=2.)}
out = {k: [] for k in ways}
for s in range(0, N, B):
    z = draws(B, s)
    for k, w in ways.items():
        q = review_ref.lives(z, how(w, B))
        assert q["alive"].all()
        late = q["wrong"][:, 96:].mean(1)                              # [unit, learner, side]
        seat = q["seat"][:, 96:]
        share = np.stack([(seat == j).sum(1) for j in range(3)], 2)     # visits [unit, learner, (L, R, N)]
        out[k].append(np.concatenate([late.reshape(B, 12), share.reshape(B, 18)], 1))
        del q
    gc.collect()
out = {k: np.concatenate(v) for k, v in out.items()}
E = lambda k, l, side=None: out[k].reshape(N, -1)[:, :12].reshape(N, 6, 2)[:, l].mean(1) if side is None else out[k][:, :12].reshape(N, 6, 2)[:, l, side]
V = lambda k, l: out[k][:, 12:].reshape(N, 6, 3)[:, l].mean(0)
print(f"{N} units, seeds {BASE}+i; L lasting, R turns round with chance 1/16; choices 97-192")
for k in ways:
    print(k)
    for l, name in enumerate(names):
        v = V(k, l)
        print(f"   {name:10s} error L {E(k,l,0).mean():.4f} R {E(k,l,1).mean():.4f} both {E(k,l).mean():.4f};  visits L {v[0]:.1f} R {v[1]:.1f} N {v[2]:.1f}; R share of L+R {v[1]/(v[0]+v[1]):.3f}")
a = "on"
for l, name in enumerate(names[1:], 1):
    print(f"   {name} - self, error of both: {mean(E(a,l)-E(a,0))}")
print("  E3 (on - off at L)", mean(E("on",0,0)-E("off",0,0)), " the same where nothing turns", mean(E("on, never turns",0,0)-E("off, never turns",0,0)))
print("  E6 (off - on, both)", mean(E("off",0)-E("on",0)), "  at R only (off - on)", mean(E("off",0,1)-E("on",0,1)))
print("  E2 on at R", mean(E("on",0,1)), " off at R", mean(E("off",0,1)))
print(round(time.time()-t0, 1), "s")
