"""Second count of experiments 22, 22B and the second look at 21C from the saved records alone. NumPy only; imports no experiment code.

--replay N also rebuilds N evenly spaced blocks of each part from their seeds (needs JAX and a GPU) and compares the
SHA-256 of what was eaten, paid and learned with the archived digest.
"""
import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHANGE = .1928                                               # how often neighbouring days differ, in every world
OVER = 1/((1/CHANGE-1.6)/.2-2)                               # world C: chance that a settled state ends
OWN, BUY, SKIP, LATE, FAKE, FREE = range(6)


def interval(x, tests, limit):
    x = np.asarray(x, float)
    z = NormalDist().inv_cdf(1-.025/tests)
    m = float(x.sum()/len(x))
    s = float(np.sqrt(((x-m)**2).sum()/(len(x)-1)/len(x)))
    low, high = m-z*s, m+z*s
    if isinstance(limit, list):
        v = "support" if limit[0] < low and high < limit[1] else "reject" if low > limit[1] or high < limit[0] else "hold"
    else:
        v = "support" if low > limit else "reject" if high < limit else "hold"
    return dict(mean=m, lower=low, upper=high, verdict=v if s > 0 else "hold")


def agree(columns, rows, tests):
    for x, r in zip(columns, rows, strict=True):
        mine = interval(x, tests, r["limit"])
        for k, v in mine.items():
            assert v == r[k] if k == "verdict" else abs(v-r[k]) < 2e-6*max(1, abs(v)), (r["name"], k, v, r[k])
        print(f"  {r['name']}: {mine['mean']:+.4f} [{mine['lower']:+.4f}, {mine['upper']:+.4f}] {mine['verdict']}")


def load(d):
    s = json.loads((d/"summary.json").read_text())
    with np.load(d/"units.npz") as f:
        a = {k: f[k] for k in f.files}
    assert s["status"] == "ok" and np.array_equal(a.get("seeds", a["seed"]), s["seed_base"]+np.arange(s["units"]))
    print(f"{s['exp_id']} {s['git_commit'][:7]} units {s['units']}")
    return a, s


def story(world, days):
    """Chance of every sequence of signs, by walking hidden states: {(signs): chance}."""
    if world == 2:
        size = np.array([1, 1, .2/OVER])
        first = {(b, k): size[k]/size.sum()/2 for b in (1, -1) for k in range(3)}
        go = lambda h: {(h[0], 1): 1.} if h[1] == 0 else {(-h[0], 0): (.8, OVER)[h[1]-1], (h[0], 2): 1-(.8, OVER)[h[1]-1]}
        show = lambda h: {h[0]: 1.}
    else:
        turn, miss = ((.02, .1), (CHANGE, 0.))[world]
        first, go = {1: .5, -1: .5}, lambda h: {h: 1-turn, -h: turn}
        show = lambda h: {h: 1-miss, -h: miss}
    now = {((), h): p for h, p in first.items()}
    for _ in range(days):
        new = {}
        for (text, h), p in now.items():
            for s, q in show(h).items():
                for j, r in go(h).items():
                    new[text+(s,), j] = new.get((text+(s,), j), 0)+p*q*r
        now = new
    out = {}
    for (text, _), p in now.items():
        out[text] = out.get(text, 0)+p
    return out


def back(world, kind):
    """Chance that the older sign returns after one or two days of the new one."""
    head = (1, 1, -1) if kind == 0 else (1, 1, -1, -1)
    s = story(world, len(head)+1)
    return s.get(head+(1,), 0)/sum(p for t, p in s.items() if t[:-1] == head)


def often():
    """[world, (neither, one, two)]"""
    out = np.zeros((3, 3))
    for w in range(3):
        for (a, b, c, d), p in story(w, 4).items():
            out[w, 1 if b == c != d else 2 if a == b != c == d else 0] += p
    return out


def chance(w):
    return 1/(1+np.exp(-w.astype(float)))


def main_part(d):
    a, s = load(d)
    p = np.array([[back(w, k) for k in (0, 1)] for w in range(3)])
    n, f = len(a["seeds"]), 96                               # 2 mirrors, 3 layouts, 16 futures
    cost = np.full((n, 3, 2, 2, 6), .25)
    cost[..., SKIP] = cost[..., FREE] = 0
    cost[..., OWN] = .25*a["paid_own"]/f
    y = a["locked"]/8/f-cost                                 # [unit, world, shape, (older again, newer again), branch]
    y = y[:, :, :, 0]*p[None, :, :, None]+y[:, :, :, 1]*(1-p[None, :, :, None])
    q, d_ = chance(a["pay"]), y[..., BUY]-y[..., SKIP]
    new = -a["old_skip"]/f
    names = list(s["lives"])
    net = a["food"]/8-a["paid"]*np.array([.25]*len(names))
    best = names.index("best" if s["stage"] == "confirm" else s["best_rule"])
    life = (net[:, :, 0]-net[:, :, best]).sum(1)/3
    if "food_rest" in a:
        life = np.concatenate([life, ((a["food_rest"][:, :, 0]-a["food_rest"][:, :, 1])/8-.25*(a["paid_rest"][:, :, 0].astype(int)-a["paid_rest"][:, :, 1])).sum(1)/3])
    ok = a["alive"][:, 1] & a["alive"][:, 2]
    mean4 = lambda v: (v[:, 1, 0]+v[:, 1, 1]+v[:, 2, 0]+v[:, 2, 1])/4
    own = mean4(q*d_)
    turned = mean4(q[:, :, ::-1]*d_)                         # the same two chances of paying, exchanged
    ahead = y[..., BUY]-y[..., LATE]
    cols = [new[:, 1, 0], new[:, 2, 0], d_[:, 1, 0], -d_[:, 2, 0], d_[:, 1, 1], d_[:, 2, 1], q[:, 1, 0]-q[:, 2, 0],
            q[:, 1, 0]-q[:, 2, 0]-q[:, 1, 1]+q[:, 2, 1], (own-turned)/2, own, own-(d_[:, 1, 0]+d_[:, 2, 0])/4, own-(d_[:, 1, 1]+d_[:, 2, 1])/4,
            own-mean4(d_), (ahead[:, 1, 0]+ahead[:, 1, 1]+ahead[:, 2, 1])/3]
    agree([c[ok] for c in cols]+[life], s["main"], 15)
    # the free choice: what it took must be what the two forced ones took, mixed by how often it paid
    mixed = np.abs((y[..., OWN]-y[..., SKIP]).mean(0)-(q*d_).mean(0)).max()
    print(f"  free choice against q x d, largest gap of a cell mean: {mixed:.5f}")
    for i, k in enumerate(names):
        assert abs(net[:, :, i].mean()-s["lives"][k]["net"]["mean"]) < 1e-9 and np.allclose((a["last"][:, :, i] == 64).mean(0), s["lives"][k]["alive"])
    if s["stage"] != "confirm":
        rules = [k for k in names if not k.startswith("own") and not k.endswith(("_cut", "_rich"))]
        assert max(rules, key=lambda k: net[:, :, names.index(k)].mean()) == s["best_rule"]
    print(f"  lifetime net food and survival recounted for {len(names)} conditions")


def extend(d):
    a, s = load(d)
    names, learners = [str(v) for v in a["names"]], [str(v) for v in a["learners"]]
    share = often()
    assert np.allclose(share, s["frequency"], atol=1e-12)
    q = {k: chance(2*a["pay"][:, :, i]) for i, k in enumerate(learners)}
    over = {k: (v*share).sum((1, 2))/3 for k, v in q.items()}
    price = np.array([.25]*len(names))
    net = {k: a["food"][:, :, i]/8-price[i]*a["paid"][:, :, i] for i, k in enumerate(names)}
    ok = a["copied_alive"].all((1, 2))
    gain, felt = a["copied_gain"].astype(float)[ok], a["copied_felt"].astype(float)[ok]
    prices = np.arange(9)/16
    apart = lambda k: over[k+"|1"]-over[k+"|0"]
    fits = lambda k: [q[k][:, 1, 1]-q[k][:, 2, 1], q[k][:, 1, 1]-q[k][:, 2, 1]-q[k][:, 1, 2]+q[k][:, 2, 2]]
    ratio = []
    for w in (0, 1):
        x, t = felt[:, :, w].mean(1), gain[:, :, w, 0].mean(1)
        m = x.mean(0)
        i = next(j for j in range(8) if m[j] >= 0 > m[j+1] or j == 7)
        c = prices[i]+(prices[i+1]-prices[i])*m[i]/(m[i]-m[i+1])
        step, gap = prices[i+1]-prices[i], m[i]-m[i+1]
        each = step*((x[:, i]-m[i])*(-m[i+1])+(x[:, i+1]-m[i+1])*m[i])/gap**2       # derivative of m_i/(m_i - m_j)
        ratio.append(c/t.mean()+each/t.mean()-c/t.mean()**2*(t-t.mean()))
    cols = [gain[:, :, 0, 4].mean(1)-.25, .5-over["trace|1"], over["reflect|1"]-.5, .5-over["reflect|0"], over["surprise|0"]-.5,
            apart("reflect")-apart("trace"), apart("surprise"), over["surprise|1"]-over["progress|1"], *fits("surprise|1"), *fits("reflect|1"), *ratio,
            (net["reflect|1"]-net["trace|1"]+net["reflect|0"]-net["trace|0"]).mean(1)/2, (net["trace|0"]-net["surprise|0"]).mean(1), (net["always|1"]-net["trace|1"]).mean(1)]
    agree(cols, s["main"], 17)
    for k, v in net.items():
        assert abs(v.mean()-s["lives"][k]["net"]["mean"]) < 1e-9
    print(f"  lifetime net food recounted for {len(names)} conditions")


def recheck(d):
    a, s = load(d)
    names = [str(v) for v in a["names"]]
    at = {(k, c): names.index(f"{k}, point {'passed' if c else 'cut'}") for k in ("own", "latest") for c in (0, 1)}
    food, live = ({k: v[:, :, i] for k, i in at.items()} for v in (a["food"]/8, a["last"] == 64))
    w = a["weights"][:, :, 0].astype(float)
    cut, passed = ((food["own", c]-food["latest", c]).sum(1)/3 for c in (0, 1))
    cols = [-w[:, 0, 1], w[:, 1, 1], w[:, 2, 1], w[:, 0, 2], w[:, 1, 2], -w[:, 2, 2], cut, cut, passed-cut,
            *((live[k, 0].astype(int)-live[k, 1]).mean(1) for k in ("latest", "own"))]
    agree(cols, s["main"], 11)
    r = interval(passed-cut, 11, [-46., 46.])
    assert r["verdict"] == s["main"][8]["same_for_practice"]


JOBS = dict(recheck=recheck, main=main_part, extend=extend)


def replay(root, stage, blocks):
    import sys
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
    import jax
    import exp22 as e
    jax.config.update("jax_default_matmul_precision", "highest")
    for part in JOBS:
        d = root/part/stage
        s, lines = json.loads((d/"summary.json").read_text()), (d/"digest.txt").read_text().splitlines()[1:]
        want = {}
        for line in lines:
            seed, _, sha = line.split()
            want.setdefault(int(seed)-s["seed_base"], []).append(sha)
        starts = [i for i in want if i >= e.CHECKED] or [0]
        for i in np.array(starts)[np.linspace(0, len(starts)-1, blocks).astype(int)]:
            assert e.rebuild(part, s, int(i)) == want[int(i)], (part, i)
        print(f"replay {part}: {blocks} of {len(starts)} blocks rebuilt from seeds with the archived SHA-256", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT/"docs/results/when-to-check")
    parser.add_argument("--stage", default="confirm")
    parser.add_argument("--part", choices=tuple(JOBS))
    parser.add_argument("--replay", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="read the second look at 21C only")
    o = parser.parse_args()
    for name, job in JOBS.items():
        if (o.part or name) == name and not (o.dry_run and name != "recheck"):
            job(o.root/name/o.stage)
    if o.replay:
        replay(o.root, o.stage, o.replay)
    print("all checks passed")
