"""Second count of experiments 24 and 24B to 24E from the saved records alone. NumPy only; imports no experiment code.

--replay N   also rebuilds N evenly spaced blocks of each part from their seeds (JAX, GPU), compares the SHA-256 of every choice and
             end weight with the archived digest, and follows eight units of each block with the float64 reference.
--second N   the implementation written from the two planning documents alone, by another worker of the same AI, for N units.
--fresh      forecasts at the end of 32 units, tested on examples that were never used.
"""
import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("plain", "known", "fade", "strength", "turning")


class Saved:
    def __init__(self, folder):
        self.s = json.loads((folder/"summary.json").read_text())
        with np.load(folder/"units.npz") as f:
            self.a = {k: f[k] for k in f.files}
        s, n = self.s, len(self.a["seed"])
        assert s["status"] == "ok" and np.array_equal(self.a["seed"], s["seed_base"]+np.arange(s["units"])) and n == s["units"]
        self.index = {k: {str(v): i for i, v in enumerate(self.a[k])} for k in self.a if self.a[k].dtype.kind == "U"}
        print(f"{s['exp_id']} {s['git_commit'][:7]} units {n}")

    def get(self, what, life, *at):
        """One number per unit. at: labels of the axes after the life, or plain positions."""
        axes = dict(p=("windows",), looks=("windows",), last=(), wrong=("learners", "spans"), at=("at_learners", "marks"), taught=())[what]
        v = self.a[what][:, self.index["names_"+what][life]]
        for axis, label in zip(axes, at):
            v = v[:, self.index[axis][str(label)]]
        for place in at[len(axes):]:
            v = v[:, place]
        return v.astype(np.float64)/{"p": 65535, "last": 65535, "looks": 1}.get(what, 16384)


def chance(z, life, window, role):
    """role 1: the side that was unknown at birth, 0: the other one, 2: coin tosses. Mean of the individual that knew L and the one that knew R."""
    if role == 2:
        return .5*z.get("p", life+"|L", window, 2)+.5*z.get("p", life+"|R", window, 2)
    return .5*z.get("p", life+"|L", window, role)+.5*z.get("p", life+"|R", window, 1-role)


def error(z, life, span, who="self", sides=(0, 1)):
    lives = [life+"|L", life+"|R"] if life+"|L" in z.index["names_wrong"] else [life]
    return sum(z.get("wrong", n, who, span, j) for n in lives for j in sides)/(len(lives)*len(sides))


def end_error(z, life, who="self"):
    """At the known side after 192 choices."""
    return .5*z.get("at", life+"|L", who, 192, 0)+.5*z.get("at", life+"|R", who, 192, 1)


def plain(z):
    def seven(on, off):
        u, k, c = (lambda life, w, r=r: chance(z, life, w, r) for r in (1, 0, 2))
        first, late, last = "1-48", "81-128", "129-176"
        return [(u(on, first)-k(on, first))-(u(off, first)-k(off, first)), u(on, first)-c(on, first), u(on, first)-u(off, first),
                (u(on+" other", "9-48")-u(off+" other", "9-48"))-(u(on+" now", "9-48")-u(off+" now", "9-48")), u(on, first)-u(on, late),
                (k(on+" new", last)-k(off+" new", last))-(k(on, last)-k(off, last)), k(on+" new", last)-u(on+" new", last)]
    main, swapped = seven("own", "off"), seven("swap", "off")
    loan = sum(error(z, n, "1-128", "borrowed")-error(z, n, "1-128") for n in ("own", "own, b"))/2
    for w in ("1-48", "9-48", "81-128"):
        for b in ("", " now", " other", " new"):
            assert np.array_equal(z.get("p", f"off{b}|L", w), z.get("p", f"off{b}|R", w)), "without points the two pasts must not differ"
    got = z.s["more"]["controls"]
    for name in (k for k in z.a if k.startswith("control ")):
        x = z.a[name].astype(float)/16384
        assert np.allclose(x.mean(0), [r["mean"] for r in got[name[8:]]], atol=2e-5), name
    ready = .5*z.get("taught", "own other|L", 1)+.5*z.get("taught", "own other|R", 0)-.5*z.get("taught", "own now|L", 1)-.5*z.get("taught", "own now|R", 0)
    print(f"  condition of H4: right after the lessons the unknown side is {ready.mean():.4f} better known, asked 0.15")
    left = {t: (.5*z.get("at", "own|L", "self", t, 1)+.5*z.get("at", "own|R", "self", t, 0)).mean() for t in (80, 96, 112, 128)}
    print("  condition of H5 and H7: error of the unknown side after", {t: round(float(v), 4) for t, v in left.items()}, "asked at most 0.10 in all")
    return dict(main=main+[loan], swap=[swapped[i]-main[i] for i in (0, 3, 5)])


def known(z):
    d = lambda life, w: chance(z, life, w, 1)-chance(z, life, w, 0)
    last = "129-176"
    k = lambda life: chance(z, life, last, 0)
    return dict(known=[d("coin", "1-48")-d("coin off", "1-48"), d("reversed", "1-48")-d("coin", "1-48"), (k("coin flip")-k("coin off flip"))-(k("coin")-k("coin off")), -d("coin flip", last),
                       error(z, "coin", "1-128", "mirror")-error(z, "coin", "1-128"), end_error(z, "coin table flip")-end_error(z, "coin flip"), end_error(z, "coin flip", "anywhere")-end_error(z, "coin flip")])


def fade(z):
    u, k = (lambda life, w, r=r: chance(z, life, w, r) for r in (1, 0))
    leave = lambda n: u(n, "1-48")-u(n, "81-128")
    more = lambda n: u(n+" renew", "81-128")-u(n, "81-128")
    back = lambda n: k(n+" new", "129-176")-u(n+" new", "129-176")
    return dict(fade=[leave("0.5 fades"), leave("2 fades"), leave("2 fades")-leave("2 lasts"), more("0.5 fades"), more("2 fades"), back("0.5 fades"), back("2 fades"), back("2 fades")-back("2 lasts"),
                      error(z, "0.5 fades", "1-128")-error(z, "0.5 lasts", "1-128"), end_error(z, "2 lasts flip")-end_error(z, "2 fades flip"), end_error(z, "2 fades table flip")-end_error(z, "2 fades flip")])


def strength(z):
    e = lambda life, who="self": z.get("wrong", life, who, "1-192", 0)
    after = lambda life: z.get("at", life, "self", 192, 0)

    def stuck(life, choices):
        p = np.stack([z.get("last", life, i) for i in range(3)], 1)
        p = np.concatenate([p, 1-p.sum(1, keepdims=True)], 1)[:, :choices]
        return (p > .6).any(1).astype(float)
    c = "changing 0.0 "
    return dict(strength=[e(c+"0.5", "anywhere")-e(c+"0.5"), e(c+"0")-e(c+"0.5"), e(c+"8")-e(c+"0"), e(c+"2")-e("changing 0.01 2"), after("lasting 0.0 2")-after("lasting 0.0 0"),
                          stuck(c+"2 random sign", 4)-stuck(c+"2", 4), e(c+"0.5")-e(c+"0.5", "not noise"), e(c+"0.5 eager")-e(c+"0.5"), stuck(c+"2 random sign", 3)-stuck(c+"2", 3)])


def turning(z):
    late = "97-192"
    p = lambda life, place: z.get("p", life, late, place)
    on, off = "0.5 lasts 1/16", "0 lasts 1/16"
    slow, slow_off = "0.5 fades 1/16", "0 fades 1/16"
    assert np.array_equal(z.get("p", off, late), z.get("p", "0 lasts 0", late)), "without points the turning must not show"
    return dict(turning=[(p(on, 1)-p(on, 0))-(p(off, 1)-p(off, 0)), error(z, on, late, sides=(1,)), error(z, on, late, sides=(0,))-error(z, off, late, sides=(0,)), p(on, 0)-p(on, 2),
                         (p(slow, 1)-p(slow, 0))-(p(slow_off, 1)-p(slow_off, 0)), error(z, off, late)-error(z, on, late)])


def word(low, high, limit):
    if isinstance(limit, list):
        return "support" if limit[0] < low and high < limit[1] else "reject" if low > limit[1] or high < limit[0] else "hold"
    return "support" if low > limit else "reject" if high < limit else "hold"


def poisson(x, reps=4000, seed=7):
    """Units weighted by Poisson(1): another way to draw units again. x: [unit, column]."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(0, reps, 100):
        w = rng.poisson(1, (100, len(x))).astype(np.float32)
        out.append(w@x/w.sum(1, keepdims=True))
    return np.concatenate(out)


def agree(name, columns, rows):
    """The same mean, interval and word as the run, and the same word when units are drawn again in another way."""
    x, z = np.stack(columns, 1), NormalDist().inv_cdf(1-.025/len(rows))
    assert x.shape[1] == len(rows)
    m, half = x.mean(0), z*x.std(0, ddof=1)/np.sqrt(len(x))
    low, high = np.quantile(poisson(x), [.025/len(rows), 1-.025/len(rows)], axis=0)
    for i, r in enumerate(rows):
        first, second = word(m[i]-half[i], m[i]+half[i], r["limit"]), word(low[i], high[i], r["limit"])
        v = first if first == second and half[i] > 0 else "hold"
        assert v == r["verdict"] and all(abs(a-r[k]) < 1e-9 for k, a in (("mean", m[i]), ("lower", m[i]-half[i]), ("upper", m[i]+half[i]))), (r["name"], m[i], half[i], v, r["verdict"])
        print(f"  {r['name']}: {m[i]:+.4f} [{m[i]-half[i]:+.4f}, {m[i]+half[i]:+.4f}] {v}; units above/at/below zero {(x[:, i] > 0).sum()}/{(x[:, i] == 0).sum()}/{(x[:, i] < 0).sum()}")


def recount(folder, part):
    z = Saved(folder)
    for name, columns in dict(plain=plain, known=known, fade=fade, strength=strength, turning=turning)[part](z).items():
        agree(name, columns, z.s["tables"][name])


# ---- with the experiment's own code, or the other implementation ----

def experiment():
    import sys
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
    import jax
    import exp24 as e
    jax.config.update("jax_default_matmul_precision", "highest")
    return e


def replay(folder, part, blocks):
    e = experiment()
    s, want = json.loads((folder/"summary.json").read_text()), {}
    for line in (folder/"digest.txt").read_text().splitlines()[1:]:
        seed, _, sha = line.split()
        want[int(seed)-s["seed_base"]] = sha
    starts, ways, audit = sorted(want), e.WAYS[part](), dict(lives=0, lives_apart=0, worst=0.)
    for i in np.array(starts)[np.linspace(0, len(starts)-1, blocks).astype(int)]:
        seeds = s["seed_base"]+np.arange(s["units"])[i:i+e.BATCH]
        z = e.draw(seeds)
        r = e.go(z, e.m.stack(list(ways.values())), e.pairs(part, list(ways)), list(ways))[0]
        assert e.stamp(r) == want[int(i)], (part, i)
        few, one = slice(-8, None), {}
        e.check({k: v[few] for k, v in z.items()}, {k: v[few] for k, v in r.items()}, list(ways.values()), one)
        audit = dict(lives=audit["lives"]+one["lives"], lives_apart=audit["lives_apart"]+one["lives_apart"], worst=max(audit["worst"], *one["worst"].values()))
    print(f"  replay {part}: {blocks} of {len(starts)} blocks rebuilt from seeds with the archived SHA-256; float64 reference on their last units: {audit}", flush=True)


KNOWN, PAST, POINTS = ("left", "right", "none", "both"), ("other", "coin", "reversed"), ("own", "table", "plain", "surprise", "constant", "single", "random")
EXTRA, WORLD = (None, "now", "other"), ("plain", "new", "renew", "flip", "changing", "turning")


def second(folder, part, units):
    """Every life but those paid by the eager table, which came later than that implementation."""
    e = experiment()
    from fluctlight import knowing_second
    s = json.loads((folder/"summary.json").read_text())
    ways = {k: w for k, w in e.WAYS[part]().items() if w["points"] < len(POINTS)}
    names, z = list(ways), e.draw(s["seed_base"]+np.arange(units))
    r, _, full = e.go(z, e.m.stack(list(ways.values())), [(names[0], names[0], 0)], names, True)
    worst, lives = {}, 0
    for u in range(units):
        tape = {("xy" if k == "follows" else k): v[u] for k, v in z.items()}
        for i, w in enumerate(ways.values()):
            how = {k: float(w[k]) for k in ("beta", "alpha", "fee", "q")} | {k: bool(w[k]) for k in ("swap", "reset", "still")}
            q = knowing_second.life(tape, dict(how, system=w["system"], known=KNOWN[w["known"]], past=PAST[w["past"]], points=POINTS[w["points"]], extra=EXTRA[w["extra"]], world=WORLD[w["world"]]))
            assert np.array_equal(q["chosen"], r["g"][u, i]), (names[i], u)
            who = [0] if POINTS[w["points"]] == "single" else range(6)
            for k, a, b in (("p", q["p"], full["p"][u, i]), ("point", q["C"], full["point"][u, i]), ("error", np.moveaxis(q["e"], 0, 1)[:, who], full["wrong"][u, i][:, who]), ("w", q["w"], r["w"][u, i]),
                            ("stock", q["body"]+q["reserve"], r["stock"][u, i])):
                worst[k] = max(worst.get(k, 0.), float(np.abs(a-b).max()))
            lives += 1
    assert max(worst.values()) < 1e-3, worst
    print(f"  second implementation, {part}: {lives} lives, {lives*192} choices, all the same; largest differences {({k: float(f'{v:.1e}') for k, v in worst.items()})}", flush=True)


def fresh(folder, units=32, samples=20_000):
    """Reducible error is what is missing on examples nobody has seen: mean squared miss = reducible error + 0.36."""
    e = experiment()
    s, way = json.loads((folder/"summary.json").read_text()), e.m.way(known=e.m.LEFT)
    z = e.draw(s["seed_base"]+np.arange(units))
    q = e.follow(z, [way], units)
    rng, theta, rule = np.random.default_rng(24), q["theta"][:, :2, 0], z["rule"][:, :, 0]                  # [unit, side, number]
    x = rule[..., None]*np.where(rng.random((*rule.shape, samples)) < .1, -1, 1)
    miss = ((x-theta[..., None])**2).mean((2, 3))
    gap = miss-.36-q["wrong"][:, -1, 0]
    print(f"  fresh examples: largest |miss - 0.36 - reducible error| {np.abs(gap).max():.4f}, mean {gap.mean():+.5f} over {gap.size} places")
    assert np.abs(gap).max() < .05 and abs(gap.mean()) < .005


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT/"docs/results/knowing")
    parser.add_argument("--stage", default="confirm")
    parser.add_argument("--part", choices=PARTS)
    parser.add_argument("--run", type=Path, help="one folder of runs/ instead of the archive (with --part)")
    parser.add_argument("--replay", type=int, default=0)
    parser.add_argument("--second", type=int, default=0)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="read the smallest record only")
    o = parser.parse_args()
    for name in [o.part] if o.part else ["known"] if o.dry_run else PARTS:
        d = o.run or o.root/name/o.stage
        if not (o.second or o.fresh) or o.replay:
            recount(d, name)
        if o.replay:
            replay(d, name, o.replay)
        if o.second:
            second(d, name, o.second)
        if o.fresh and name == "plain":
            fresh(d)
    print("all checks passed")
