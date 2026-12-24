"""Second count of experiments 23, 23B, 23C and the repeated price test from the saved records alone. NumPy only; imports no experiment code.

--after prints the counts made after the confirmation (when lives ended, who was saved or lost, survivors alone); none is judged.
--replay N also rebuilds N evenly spaced blocks of each part from their seeds (needs JAX and a GPU) and compares the
SHA-256 with the archived digest. --old reads the nine prices of 22B again. --review recounts what the review after the experiment
found in 23C and 23R; --forecast asks whether the other series D was ever learned (rebuilds 1,024 units of development draws; needs JAX).
"""
import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATHS = ("UU", "NN", "UN", "NU")


def quantile(tests):
    return NormalDist().inv_cdf(1-.025/tests)


def interval(x, tests):
    x = np.asarray(x, float)
    m = float(x.sum()/len(x))
    s = float(np.sqrt(((x-m)**2).sum()/(len(x)-1)/len(x)))
    return m, m-quantile(tests)*s, m+quantile(tests)*s


def word(low, high, limit):
    if isinstance(limit, list):
        return "support" if limit[0] < low and high < limit[1] else "reject" if low > limit[1] or high < limit[0] else "hold"
    return "support" if low > limit else "reject" if high < limit else "hold"


def share_bound(k, n, tail):
    """Largest share for which seeing k or fewer of n still has the chance `tail`, by scanning shares."""
    p = np.linspace(0, .2, 400001)[1:]
    term, seen = np.exp(n*np.log1p(-p)), 0.
    for i in range(k+1):
        seen = seen+term
        term = term*(n-i)/(i+1)*p/(1-p)
    return float(p[seen > tail].max())


def agree(columns, rows):
    for x, r in zip(columns, rows, strict=True):
        m, low, high = interval(x, len(rows))
        if "bound" in r:                                     # no difference asked for: the wider of two intervals
            u = share_bound(int(np.count_nonzero(x)), len(x), .025/len(rows))
            low, high = min(low, -u), max(high, u)
        v = word(low, high, r["limit"]) if high > low else "hold"
        assert v == r["verdict"] and all(abs(a-r[k]) < 2e-6*max(1, abs(a)) for k, a in (("mean", m), ("lower", low), ("upper", high))), (r["name"], m, low, high, v, r)
        print(f"  {r['name']}: {m:+.4f} [{low:+.4f}, {high:+.4f}] {v}")


def load(d):
    s = json.loads((d/"summary.json").read_text())
    with np.load(d/"units.npz") as f:
        a = {k: f[k] for k in f.files}
    assert s["status"] == "ok" and np.array_equal(a["seed"], s["seed_base"]+np.arange(s["units"]))
    print(f"{s['exp_id']} {s['git_commit'][:7]} units {s['units']}")
    return a, s


class Book:
    """Everything is counted per life first, then averaged over the three worlds of a unit."""

    def __init__(self, a, s):
        self.n = {str(k): i for i, k in enumerate(a["names"])}
        whole, first = (a["food"+k]*.125-a["fee"+k]*.0625 for k in ("", "48"))
        self.gain, self.later, self.last, self.q = whole, whole-first, a["last"], a.get("q")
        for k, r in s["lives"].items():
            i = self.n[k]
            assert abs(whole[:, :, i].mean()-r["net"]["mean"]) < 1e-6 and np.allclose([(self.last[:, :, i] >= d).mean() for d in s["marks"]], r["alive"])
        print(f"  lifetime net food and survival recounted for {len(self.n)} conditions")

    def _unit(self, v, k):
        x = v[:, :, self.n[k]].astype(float)
        return (x[:, 0]+x[:, 1]+x[:, 2])/3

    def food(self, k):
        return self._unit(self.gain, k)

    def after(self, k):
        return self._unit(self.later, k)

    def lived(self, k, day):
        return self._unit(self.last >= day, k)

    def chance(self, k):
        return self._unit(self.q, k)

    def half(self, k, a="U", b="N"):
        return self.food("F0") if k == "F0" else .5*self.food(f"{k}|{a}")+.5*self.food(f"{k}|{b}")


def shares(b, best, rivals, tests, cue="U", points=20001):
    """The same question on a fine grid of shares: is the lowest line of all rivals above 0 anywhere?"""
    p = np.linspace(0, 1, points)[:, None]
    get = lambda c: np.array([interval(b.food(f"{best}|{c}")-(b.food("F0") if k == "F0" else b.food(f"{k}|{c}")), tests) for k in rivals])
    u, n = get(cue), get("N")
    line = [((p*u[:, i]+(1-p)*n[:, i]) > 0).all(1) for i in range(3)]
    mean, low, high = line
    span = lambda v: [float(p[v].min()), float(p[v].max())] if v.any() else None
    return "support" if low.any() else "hold" if high.any() else "reject", span(low), span(mean)


def compare(name, mine, r):
    v, low, mean = mine
    assert v == r["verdict"], (name, v, r["verdict"])
    for a, b in ((low, r["sure"]), (mean, r["point"])):
        assert (a is None) == (b is None) and (a is None or np.allclose(a, b, atol=1e-4)), (name, a, b)
    print(f"  {name}: {v}, clearly ahead for shares {low}, means ahead for {mean}")


def main_part(d):
    a, s = load(d)
    b, pick = Book(a, s), s["picks"]
    gap = lambda c, day, p, o: b.lived(f"{p}|{c}", day)-b.lived(f"{o}|{c}", day)
    r = b.half("R90")
    agree([gap("U", 48, "R90", "R50"), gap("N", 48, "R50", "R90"), gap("U", 96, "90-50", "50-90-50"), gap("N", 96, "50-90-50", "90-50"),
           b.food("R90|N")-b.food("F90|N"), *(r-b.half(k) for k in ("F90", "R50", pick["constant"], pick["by_age"]))], s["tables"]["main"])
    dead = lambda day: 1-b.lived("shock F50|U", day)
    agree([gap("U", 48, "F90", "F50"), gap("U", 48, "rich F90", "rich F50"), gap("U", 96, "shock 50-90-50", "shock F50"), 2*dead(48)-dead(96)], s["tables"]["poor"])
    m = s["mix"]
    compare("X1", shares(b, "R90", m["rivals"][:2], m["tests"]), m["X1"])
    compare("X2", shares(b, "R90", m["rivals"], m["tests"]), m["X2"])
    if s["stage"] != "confirm":
        top = lambda names: max(names, key=lambda k: b.half(k).mean())
        assert pick == dict(constant=top(("F0", "F10", "F50", "F90", "F100")), by_age=top(m["rivals"][6:]))


def switch(d):
    a, s = load(d)
    b, pairs = Book(a, s), [str(k) for k in a["pairs"]]
    both = {k: np.where(a["days"][:, :, i, None] < 48, 0, a["pair"][:, :, i].astype(float)) for i, k in enumerate(pairs)}
    diff = lambda k: (both[k][..., 0]-both[k][..., 1]).sum(1)/3
    then = s["picks"]["then"]
    last = lambda k: a["last"][:, :, b.n[k]].astype(int)
    for k, (x, y, cap) in {"UU-UN": ("R90|UU", "R90|UN", 96), "NU-NN": ("R90|NU", "R90|NN", 96), "S1": ("R90|NN", "R90 hungry|NN", 256), "S2": ("R90|UN", "R90 hungry|UN", 256),
                           "S3": ("R50|NN", "R50 hungry|NN", 256), "fall UN": ("R90|UN", "R90|UN", 96), "rise NU": ("R90|NU", "R90|NU", 96),
                           "reads rise NU": ("R90 reads|NU", "R90 reads|NU", 96), "reads NU-NN": ("R90 reads|NU", "R90 reads|NN", 96)}.items():
        assert np.array_equal(a["days"][:, :, pairs.index(k)], np.minimum(np.minimum(last(x), last(y)), cap)), k
    agree([diff("UU-UN"), diff("NU-NN"), b.after("R90|UN")-b.after("R90 stop|UN"), b.after("R90|NU")-b.after("R90 stop|NU"), -diff("fall UN"), diff("rise NU"),
           sum(b.after("R90|"+p) for p in PATHS)/4-sum(b.after(f"{then}|{p}") for p in PATHS)/4], s["tables"]["switch"])
    agree([diff(k) for k in ("S1", "S2", "S3")], s["tables"]["sated"])
    agree([diff("reads rise NU"), diff("reads NU-NN"), b.after("R90 reads|NU")-b.after("R90|NU")], s["tables"]["read"])
    if s["stage"] != "confirm":
        assert then == max(("then0", "then10", "then50", "then90", "then100"), key=lambda n: sum(b.after(f"{n}|{p}").mean() for p in PATHS))
    with np.load(d/"checked.npz") as f:                      # the first two units keep every day: chances from the weights themselves
        q = (1/(1+np.exp(-2*f["pay"].astype(float)))*often()[None, :, None, None]).sum(-1)
        for i, k in enumerate(pairs):
            if k == "UU-UN":
                for j, n in enumerate(("R90|UU", "R90|UN")):
                    day = np.maximum(a["days"][:2, :, i].astype(int), 1)-1
                    assert np.abs(np.take_along_axis(q[:, :, b.n[n]], day[..., None], -1)[..., 0]-a["pair"][:2, :, i, j]).max() < 1e-6


def audit(d):
    a, s = load(d)
    b, age = Book(a, s), s["picks"]["by_age"]
    f0, slips = b.food("F0"), lambda k: b.half(k, "M")
    agree([b.half("W")-f0, b.half("W")-b.half(age), b.half("W")-b.half("R90"), b.half("W")-b.half("A"), b.half("A")-f0, slips("W")-f0, slips("A")-slips("W"),
           b.chance("A|NU")-b.chance("W|NU"), b.food("W|U")-b.food("sham W|U"), b.chance("A|U")-b.chance("A|D"), b.chance("surprise|U")-b.chance("surprise|D"),
           b.chance("progress|D")-b.chance("progress|U")], s["tables"]["audit"])
    for k in ("W", "A", "R90"):
        for c in "UM":
            compare(f"{k}, {c} and N", shares(b, k, s["wins"]["rivals"], 2*len(s["wins"]["rivals"]), c), s["wins"][f"{k}, {c} and N"])


def price(d):
    a, s = load(d)
    p, ok = a["prices"], a["alive"].all((1, 2))
    assert np.array_equal(p, np.arange(41)/32) and int(ok.sum()) == s["used"]["used"]
    z = quantile(84)
    for w, (name, limit) in enumerate((("trace", [.1, .2]), ("reflect", [.7, 1.3]))):
        r, x, v = s["tables"]["price"][w], a["felt"][ok][:, w].astype(float), a["gain"][ok][:, w, 0].astype(float)
        m, h = x.mean(0), z*x.std(0, ddof=1)/np.sqrt(len(x))
        signs = "".join("+" if t > 0 else "-" if t < 0 else "0" for t in m)
        assert signs == "+"*signs.count("+")+"-"*signs.count("-") and 0 < signs.count("+") < 41, (name, signs)      # one turn, inside the range
        i = signs.count("+")-1
        c = p[i]+(p[i+1]-p[i])*m[i]/(m[i]-m[i+1])
        mv, hv = v.mean(), z*v.std(ddof=1)/np.sqrt(len(v))
        a_, b_ = p[(m-h > 0)].max(), p[(m+h < 0)].min()
        low, high = a_/(mv+hv), b_/(mv-hv)
        assert np.allclose([c, mv, low, high], [r["price"], r["value"], r["lower"], r["upper"]], rtol=1e-5) and word(low, high, limit) == r["verdict"]
        print(f"  {name}: turns at {c:.5f}, between {a_} and {b_}; value {mv:.5f}; ratio {c/mv:.4f} [{low:.4f}, {high:.4f}] {r['verdict']}")
        if name == "reflect":                                # the lesson again from the bodies at night alone
            body, square = (a[k][ok][:, w].astype(float).mean(0) for k in ("body", "square"))
            lack = 1-.2*body+square/100
            assert np.abs(lack[:, 1]-lack[:, 0]-m).max() < 2e-5
            spread = ((square-body**2)[:, 1]-(square-body**2)[:, 0])/100
            print(f"  reflect: lesson from bodies agrees to {np.abs(lack[:, 1]-lack[:, 0]-m).max():.1e}; at the turn the spread gives {np.interp(c, p, spread):+.5f}, the mean body {np.interp(c, p, m-spread):+.5f}")


def often():
    """[world, (neither, one, two)]: how often a day begins after each shape, by walking hidden states."""
    change, out = .1928, np.zeros((3, 3))
    over = 1/((1/change-1.6)/.2-2)
    for w in range(3):
        if w == 2:
            size = np.array([1, 1, .2/over])
            now = {((), (b, k)): size[k]/size.sum()/2 for b in (1, -1) for k in range(3)}
            go = lambda h: {(h[0], 1): 1.} if h[1] == 0 else {(-h[0], 0): (.8, over)[h[1]-1], (h[0], 2): 1-(.8, over)[h[1]-1]}
            show = lambda h: {h[0]: 1.}
        else:
            turn, miss = ((.02, .1), (change, 0.))[w]
            now, go, show = {((), 1): .5, ((), -1): .5}, lambda h: {h: 1-turn, -h: turn}, lambda h: {h: 1-miss, -h: miss}
        for _ in range(4):
            new = {}
            for (text, h), p in now.items():
                for sign, q in show(h).items():
                    for j, r in go(h).items():
                        new[text+(sign,), j] = new.get((text+(sign,), j), 0)+p*q*r
            now = new
        for ((a, b, c, d), _), p in now.items():
            out[w, 1 if b == c != d else 2 if a == b != c == d else 0] += p
    return out


def nine_old_prices():
    """The finding of the review: in the old range reflect never turns, and the published 1.270 was a line drawn on."""
    with np.load(ROOT/"docs/results/when-to-check/extend/confirm/units.npz") as f:
        ok, felt, gain = f["copied_alive"].all((1, 2)), f["copied_felt"].astype(float), f["copied_gain"].astype(float)
    p = np.arange(9)/16
    for w, k in enumerate(("trace", "reflect")):
        m, v = felt[ok][:, :, w].mean((0, 1)), gain[ok][:, :, w, 0].mean()
        inside = bool((m > 0).any() and (m < 0).any())
        print(f"22B {k}, {ok.sum()} units: smallest lesson {m.min():+.6f}, value {v:.6f}, turns inside 0-0.5: {inside}")
        assert inside == (k == "trace")
        for text, i, deg in (("last two prices", slice(-2, None), 1), ("line", slice(None), 1), ("parabola", slice(None), 2)):
            if not inside:
                print(f"  drawn on by the {text}: {min(r for r in np.roots(np.polyfit(p[i], m[i], deg)).real if r > 0)/v:.4f}")


def after(root, stage):
    """Counted after the results were known. Lives, not units: each of the three worlds of a unit is one life."""
    half = lambda x: 1.96*x.std(ddof=1)/np.sqrt(len(x))
    for name in ("main", "switch", "audit"):
        a, s = load(root/name/stage)
        b = Book(a, s)
        last, n = a["last"].astype(int), b.n
        for k in (k for k in n if k.split("|")[0] in ("F0", "F50", "F90", "F100", "R50", "R90", "W", "A", "sham W")):
            v, dead = last[:, :, n[k]], last[:, :, n[k]] < 256
            by = [100*(v[dead] < d).mean() for d in (16, 48)]
            print(f"  {k:9s} net {b.gain[:, :, n[k]].mean():7.1f}  died {100*dead.mean():5.2f}%, of these by day 16 {by[0]:5.1f}%, by day 48 {by[1]:5.1f}%"
                  f"  survivors' net {b.gain[:, :, n[k]][~dead].mean():7.1f}  days paid {a['paid'][:, :, n[k]].mean():5.1f}")
        rows = [r for t in s["tables"].values() for r in t]
        print(f"  resampled intervals give the same word in {sum(r['verdict'] == r.get('resampled_verdict', r['verdict']) for r in rows)} of {len(rows)} inequalities")
        if name == "main":
            for c in "UN":
                x, y = (last[:, :, n[f"{k}|{c}"]] >= 48 for k in ("R90", "R50"))
                print(f"  {c}, day 48, nine in ten against one half: {(x & ~y).sum()} lives saved, {(y & ~x).sum()} lost, of {x.size}")
            d = b.food("R90|N")-b.food("F0")
            print(f"  N, R90 - never: {d.mean():.1f} +- {half(d):.1f}")
        if name == "audit":
            for x, y in (("W|U", "F100|U"), ("W|N", "F0"), ("W|M", "A|M"), ("W|NU", "A|NU"), ("W|UN", "A|UN")):
                d = b.food(x)-b.food(y)
                print(f"  {x} - {y}: {d.mean():+.2f} +- {half(d):.2f}")


def spoken(text, x):
    half = 1.96*x.std(ddof=1)/np.sqrt(len(x))
    print(f"  {text}: {x.mean():+.3f} [{x.mean()-half:+.3f}, {x.mean()+half:+.3f}], sd {x.std(ddof=1):.3f}, units above/at/below zero {(x > 0).sum()}/{(x == 0).sum()}/{(x < 0).sum()}")


def review(root, stage):
    """After the fact: who paid how much for the useless rule D, and where the difference between A and W comes from."""
    a, _ = load(root/"audit"/stage)
    n = {str(k): i for i, k in enumerate(a["names"])}
    of = lambda what, k: a[what][:, :, n[k]].astype(float)
    for arm in ("progress", "R50", "surprise"):
        q, days, last = ({c: of(k, f"{arm}|{c}") for c in "UDN"} for k in ("q", "paid", "last"))
        print(f"{arm}: chance at the end, days paid, share of lived days paid, days lived")
        for c in "UDN":
            print(f"  {c}: {100*q[c].mean():.2f}%, {days[c].mean():.2f}, {100*days[c].sum()/last[c].sum():.1f}%, {last[c].mean():.2f}")
        for x, y in ("DN", "DU"):
            spoken(f"{x} - {y}, chance (points)", 100*(q[x]-q[y]).mean(1))
            spoken(f"{x} - {y}, days", (days[x]-days[y]).mean(1))
    net = lambda s, k, late: ((s("food", k)-late*s("food48", k))/8-(s("fee", k)-late*s("fee48", k))/16)
    print("the cue starts to work on day 49: A - W")
    whole, late = (net(of, "A|NU", v)-net(of, "W|NU", v) for v in (0, 1))
    both = (of("last", "A|NU") >= 48) & (of("last", "W|NU") >= 48)
    spoken("whole life", whole.mean(1))
    spoken("after day 48, everyone born", late.mean(1))
    some = both.any(1)
    spoken(f"after day 48, both alive then ({both.sum()} pairs), mean per unit", (late*both).sum(1)[some]/both.sum(1)[some])
    print(f"  the same, mean of pairs {late[both].mean():+.3f}; dead by day 48: A {100*(of('last', 'A|NU') < 48).mean():.1f}%, W {100*(of('last', 'W|NU') < 48).mean():.1f}%")
    b, _ = load(root/"switch"/stage)
    m = {str(k): i for i, k in enumerate(b["names"])}
    of = lambda what, k: b[what][:, :, m[k]].astype(float)
    x, ends = net(of, "R90 reads|NU", 1)-net(of, "R90|NU", 1), [of("last", k) == 256 for k in ("R90 reads|NU", "R90|NU")]
    for text, k in (("both live to the end", ends[0] & ends[1]), ("only one does", ends[0] ^ ends[1]), ("neither", ~ends[0] & ~ends[1])):
        print(f"  23R, reads - usual after day 48, {text}: {k.sum()} pairs, share of the mean {x[k].sum()/x.size:+.3f}")
    print(f"  23R, all: {x.mean():+.3f}")


def forecast(units=1024):
    """One day ahead, paying every morning: does the forecaster of 23C ever know D better than nothing at all (1)?"""
    import sys
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
    import exp23 as e
    _, cues, signs = e.draw(241_000_000+np.arange(units))
    each = np.arange(units)
    for name, kind in (("U", 1), ("D", 3), ("N", 0)):
        for w in range(3):
            theta, held, seen, miss, got = np.zeros((units, 3)), np.zeros((units, 3)), np.zeros((units, 3), int), [], []
            for day in range(4, signs.shape[2]):
                p = signs[:, w, day-4:day].T
                shape = np.where((p[1] == p[2]) & (p[2] != p[3]), 1, np.where((p[0] == p[1]) & (p[1] != p[2]) & (p[2] == p[3]), 2, 0))
                x, old, store = p[3]*cues[:, w, kind, day], theta[each, shape], held[each, shape]
                odd = seen[each, shape] % 2 == 0                 # every other example is only kept, to test the next change
                new = np.where(odd, old, old+.25*(x-old))
                miss.append((x-old)**2)
                got.append(np.where(odd, 0, (store-old)**2-(store-new)**2))
                held[each, shape], theta[each, shape] = np.where(odd, x, store), new
                seen[each, shape] += 1
            x = np.stack(miss[64:], 1).mean(1)
            print(f"  {name}, world {'ABC'[w]}: mean squared miss {x.mean():.3f} +- {1.96*x.std()/units**.5:.3f} (knows nothing: 1), scored improvement {np.mean(got[64:]):+.4f}")


JOBS = dict(price=price, main=main_part, switch=switch, audit=audit)


def replay(root, stage, blocks, only):
    import sys
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
    import jax
    import exp23 as e
    jax.config.update("jax_default_matmul_precision", "highest")
    for name in only:
        d = root/name/stage
        s, want = json.loads((d/"summary.json").read_text()), {}
        for line in (d/"digest.txt").read_text().splitlines()[1:]:
            seed, _, sha = line.split()
            want[int(seed)-s["seed_base"]] = sha
        starts = sorted(want)
        for i in np.array(starts)[np.linspace(0, len(starts)-1, blocks).astype(int)]:
            assert e.rebuild(name, s, int(i)) == want[int(i)], (name, i)
        print(f"replay {name}: {blocks} of {len(starts)} blocks rebuilt from seeds with the archived SHA-256", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT/"docs/results/checking-habit")
    parser.add_argument("--stage", default="confirm")
    parser.add_argument("--part", choices=tuple(JOBS))
    parser.add_argument("--run", type=Path, help="one folder of runs/ instead of the archive (with --part)")
    parser.add_argument("--replay", type=int, default=0)
    parser.add_argument("--old", action="store_true", help="the nine prices of 22B only")
    parser.add_argument("--after", action="store_true", help="counts made after the confirmation, nothing judged")
    parser.add_argument("--review", action="store_true", help="the counts of the review after the experiment, nothing judged")
    parser.add_argument("--forecast", action="store_true", help="was the other series D ever learned? nothing judged")
    parser.add_argument("--dry-run", action="store_true", help="the same as --old: reads one small file")
    o = parser.parse_args()
    if o.old or o.dry_run:
        nine_old_prices()
    elif o.after:
        after(o.root, o.stage)
    elif o.review or o.forecast:
        if o.review:
            review(o.root, o.stage)
        if o.forecast:
            forecast()
    else:
        only = [o.part] if o.part else list(JOBS)
        for name in only:
            JOBS[name](o.run or o.root/name/o.stage)
        if o.replay:
            replay(o.root, o.stage, o.replay, only)
    print("all checks passed")
