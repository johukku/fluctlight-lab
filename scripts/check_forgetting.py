"""Second count of experiments 25 and 25B to 25H from the saved records alone. NumPy only; imports no experiment code.

--choices    follows every unit's forecast through its saved choices and its draws, made again from the seeds: errors, losses and rounds must be the saved ones.
--replay N   also rebuilds N evenly spaced blocks of each part from their seeds (JAX, GPU), compares the SHA-256 of every choice and end weight with
             the archived digest, and follows the last units of each block with the float64 reference.
--second N   the implementation written from the two planning documents alone, by another worker of the same AI, for N units.
"""
import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FAMILY = dict(plain=13, free=13, change=13, timing=8, aware=5, rare=6, patient=5, habit=6)       # inequalities judged together
CHANCES = {"1/2": .5, "1/4": .25, "1/8": .125, "1/16": .0625, "1/32": .03125, "1/64": .015625, "0": 0.}


class Saved:
    def __init__(self, folder):
        self.s = json.loads((folder/"summary.json").read_text())
        with np.load(folder/"units.npz") as f:
            self.a = {k: f[k] for k in f.files}
        s, n = self.s, len(self.a["seed"])
        assert s["status"] in ("ok", "audit failed") and np.array_equal(self.a["seed"], s["seed_base"]+np.arange(s["units"])) and n == s["units"]
        self.index = {k[6:]: {str(v): i for i, v in enumerate(self.a[k])} for k in self.a if k.startswith("names_")}
        print(f"{s['exp_id']} {s['git_commit'][:7]} units {n}"+("" if s["status"] == "ok" else f"  AUDIT FAILED: {s['checks']['beyond']}"))

    def get(self, what, life, *at):
        """One number per unit."""
        v = self.a[what][(slice(None), self.index[what][life], *at)].astype(np.float64)
        return v/65535 if what in ("late", "branch_p") else v if what in ("fell", "e_turned", "lost") else v/16384


def rounds(z, life):
    """Erased while known, less the first time. Always of the forecast in which erasing works."""
    n = z.get("fell", life, 0, 1)
    return np.where(n > 0, n-1, 0.)


def plain(z):
    p, e = (lambda life: z.get("late", life, 0, 1)), (lambda life: z.get("e_late", life, 0))
    assert np.array_equal(p("off"), p("off sham")) and np.array_equal(p("G sham"), p("D sham")), "what cannot be told apart must be the same"
    return [p("G")-p("G sham"), p("G")-p("D"), e("G")-e("D")]


def free(z):
    p, e = (lambda life: z.get("late", life, 0, 1)), (lambda life, own=0: z.get("e", life, own))
    assert np.array_equal(p("off"), p("off sham")) and np.array_equal(p("G sham"), p("D sham")) and np.array_equal(rounds(z, "off"), rounds(z, "off sham"))
    k = rounds(z, "G")
    return [p("G")-p("G sham"), k-rounds(z, "G sham"), k-rounds(z, "off"), e("G")-e("G", 1), k-rounds(z, "D"), e("G")-e("D")]


def change(z):
    p, e, m = ({t: (lambda life, t=t, what=what: z.get("branch_"+what, life, t)) for t in (0, 1)} for what in ("p", "error", "mixed"))
    return [(p[1]("D")-p[0]("D"))-(p[1]("D coin")-p[0]("D coin")), .5*(m[0]("D")+m[1]("D")-e[0]("D")-e[1]("D")), e[1]("G")-e[1]("D"), e[0]("G")-e[0]("D")]


def timing(z):
    p, e = (lambda life, what: z.get("late", life, 0, what)), (lambda life: z.get("e", life, 0))
    return [p("G sham", 1)-p("I", 1), e("D")-e("I"), e("G")-e("I"), p("D", 0)-p("off", 0), e("J")-e("I"), e("G turning")-e("I turning"), z.get("e_turned", "I turning")-z.get("e_turned", "G turning"), e("L")-e("I")]


def aware(z):
    e = lambda life: z.get("e_late", life, 0)
    return [z.get("late", "G sees", 1, 1)-z.get("late", "G sham sees", 1, 1), e("G sees")-e("I sees"), e("G sees")-e("G"), e("G")-e("D"), e("D sees")-e("I sees")]


def rare(z):
    def r(life, h):
        return (1-CHANCES[h])*z.get("branch_error", f"{life} {h}", 0)+CHANCES[h]*z.get("branch_error", f"{life} {h}", 1)
    return [r("always", "1/2")-r("D", "1/2"), r("D", "1/2")-r("rule", "1/2"), r("D", "1/32")-r("never", "1/32"), r("rule", "1/64")-r("never", "1/64"), r("G", "1/32")-r("D", "1/32"),
            z.get("late", "D 1/2", 1, 1)-z.get("late", "D 1/2", 0, 1)]


def patient(z):
    e = lambda life: z.get("e_late", life, 0)
    return [e("G .95")-e("G .5"), z.get("late", "G .95", 0, 1)-z.get("late", "G .5", 0, 1), e("I .95")-e("I .5"), e("G .95")-e("I .95"), e("D .5")-e("I .5")]


def habit(z):
    p, e = (lambda life, which=0: z.get("late", life, which, 1)), (lambda life: z.get("e_late", life, 0))
    return [p("G")-p("G sham"), e("G")-e("off"), p("G sees", 1)-p("G sham sees", 1), e("D")-e("off"), e("I")-e("off"), p("G .95")-p("G .5")]


PARTS = dict(plain=plain, free=free, change=change, timing=timing, aware=aware, rare=rare, patient=patient, habit=habit)


def word(low, high, limit):
    if isinstance(limit, list):
        a, b = (-np.inf if limit[0] is None else limit[0]), limit[1]
        return "support" if a < low and high < b else "reject" if low > b or high < a else "hold"
    return "support" if low > limit else "reject" if high < limit else "hold"


def poisson(x, reps=4000, seed=7):
    """Units weighted by Poisson(1): another way to draw units again. x: [unit, column]."""
    rng, out, full = np.random.default_rng(seed), [], np.isfinite(x)
    filled = np.where(full, x, 0).astype(np.float64)
    for _ in range(0, reps, 100):
        w = rng.poisson(1, (100, len(x))).astype(np.float64)
        out.append(w@filled/(w@full))
    return np.concatenate(out)


def recount(folder, part):
    """The same mean, interval and word as the run, and the same word when units are drawn again in another way."""
    saved = Saved(folder)
    rows, x = saved.s["table"], np.stack(PARTS[part](saved), 1)
    tail = .05/(2*FAMILY[part])
    z = NormalDist().inv_cdf(1-tail)
    assert x.shape[1] == len(rows)
    low, high = np.quantile(poisson(x), [tail, 1-tail], axis=0)
    for i, r in enumerate(rows):
        v = x[np.isfinite(x[:, i]), i]
        m, half = v.mean(), z*v.std(ddof=1)/np.sqrt(len(v))
        first, second = word(m-half, m+half, r["limit"]), word(low[i], high[i], r["limit"])
        verdict = first if first == second and half > 0 else "hold"
        assert verdict == r["verdict"] and all(abs(a-r[k]) < 1e-6 for k, a in (("mean", m), ("lower", m-half), ("upper", m+half))), (r["name"], m, half, verdict, r["verdict"])
        print(f"  {r['name']}: {m:+.4f} [{m-half:+.4f}, {m+half:+.4f}] {verdict}; units above/at/below zero {(v > 0).sum()}/{(v == 0).sum()}/{(v < 0).sum()}")
    return saved


# ---- from the choices ----

def draws(seed, slots):
    """What decides a forecast once the choices are known, made again from the table in the plan."""
    g = lambda purpose: np.random.default_rng([int(seed), purpose])
    marks = lambda purpose, *shape: 1-2*(g(purpose).random(shape) < .1)
    return 2*g(0).integers(0, 2)-1, marks(1, 8), marks(3, slots), g(5).random(slots).astype(np.float32)


def choices(folder, part, limit=None):
    """Errors, losses and rounds of the followed lives from bits and seeds."""
    z = Saved(folder)
    if "choices" not in z.a:
        print("  no choices are kept of this part")
        return
    names, seeds, slots = [str(v) for v in z.a["names_choices"]], z.a["seed"][:limit], z.s["slots"]
    periods = part in ("plain", "change", "rare")
    bits = np.unpackbits(z.a["choices"][:limit], axis=-1)
    if periods:
        g = np.zeros((len(seeds), len(names), slots), np.uint8)
        g[:, :, ::8] = bits[..., :slots//8]
    else:
        g = 2*bits[..., 0:2*slots:2]+bits[..., 1:2*slots:2]
    rule0, early, y, turn = (np.stack(v) for v in zip(*[draws(s, slots) for s in seeds]))
    worst, compared = {}, 0
    for j, name in enumerate(names):
        h = CHANCES[name.split()[-1]] if part == "rare" else 1/2 if part == "change" else 1/32 if name.endswith("turning") else 0
        opening = np.arange(slots) % 8 == 0
        flips = (turn < np.float32(h)) & (opening | (not periods))
        rule = rule0[:, None]*np.cumprod(np.where(flips, -1, 1), 1)
        x = np.zeros((len(seeds), 2))                       # erasing works, erasing does nothing
        if not name.endswith("new"):
            for i in range(8):
                x += (early[:, i]*rule0)[:, None]/4-x/4
        total, late, fell, gone, near, since = np.zeros_like(x), np.zeros_like(x), np.zeros((len(seeds), 2, 3)), np.zeros_like(x), np.zeros((len(seeds), 2)), np.full(len(seeds), 10**6)
        own = 1 if "sham" in name or "none" in name or "pays" in name else 0
        for t in range(slots):
            mean = .8*rule[:, t, None]
            erase = g[:, j, t] == 1
            miss = (x-mean)**2
            for i, at_most in enumerate((.05, .1, .2)):
                fell[:, :, i] += erase[:, None] & (miss <= at_most)
            gone += np.where(erase[:, None], .64-miss, 0)
            x[erase, 0] = 0
            lesson = np.ones(len(seeds), bool) if periods else g[:, j, t] == 0
            x = np.where(lesson[:, None], x*.75+.25*(rule[:, t]*y[:, t])[:, None], x)
            miss = (x-mean)**2
            total += miss
            late += miss*(t >= slots//2)
            since = np.where(flips[:, t], 0, since+1)
            near += np.stack([miss[:, own]*(since < 16), since < 16], 1)
        with np.errstate(invalid="ignore"):
            got = dict(e=total/slots, e_late=late/(slots/2), e_end=miss, fell=fell, lost=gone, e_turned=near[:, 0]/near[:, 1])
        for what, v in got.items():
            if what in z.index and name in z.index[what]:
                kept = z.a[what][:limit, z.index[what][name]].astype(float)/(16384 if what in ("e", "e_late", "e_end") else 1)
                off = np.abs(np.minimum(v, 65535/16384)-kept) if what in ("e", "e_late", "e_end") else np.abs(v-kept)
                assert np.array_equal(np.isnan(v), np.isnan(kept))
                worst[what], compared = max(worst.get(what, 0.), float(np.nanmax(off))), compared+int(np.isfinite(off).sum())
    assert compared and worst.get("fell", 0) == 0 and max((worst.get(k, 0) for k in ("e", "e_late", "e_end")), default=0) < 4e-5 and worst.get("lost", 0) < 2e-3 and worst.get("e_turned", 0) < 1e-5, worst
    print(f"  from choices and seeds, {part}: {len(names)} lives of {len(seeds)} units, {compared} numbers, largest differences {({k: float(f'{v:.1e}') for k, v in worst.items()})}", flush=True)


# ---- with the experiment's own code, or the other implementation ----

def experiment():
    import sys
    sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
    import jax
    import exp25 as e
    jax.config.update("jax_default_matmul_precision", "highest")
    return e


def replay(folder, part, blocks):
    e = experiment()
    s, want = json.loads((folder/"summary.json").read_text()), {}
    for line in (folder/"digest.txt").read_text().splitlines()[1:]:
        seed, _, sha = line.split()
        want[int(seed)-s["seed_base"]] = sha
    starts, ways, total, beyond = sorted(want), e.WAYS[part](), dict(lives=0, lives_apart=0), []
    for i in np.array(starts)[np.linspace(0, len(starts)-1, blocks).astype(int)]:
        seeds, one = s["seed_base"]+np.arange(s["units"])[i:i+e.BATCH[part]], {}
        z = e.draw(seeds, part)
        r, _, full = e.go(z, e.m.stack(list(ways.values())), True)
        assert e.stamp(r) == want[int(i)], (part, i)
        few = slice(-e.CHECKED[part], None)                 # other units than those checked in the run
        e.check(part, {k: v[few] for k, v in z.items()}, {k: v[few] for k, v in r.items()}, {k: v[few] for k, v in full.items()}, list(ways.values()), one)
        total, beyond = {k: v+one[k] for k, v in total.items()}, beyond+one["beyond"]
    print(f"  replay {part}: {blocks} of {len(starts)} blocks rebuilt from seeds with the archived SHA-256; float64 reference on their last units: {total}, rounding beyond its limits: {beyond or 'nowhere'}", flush=True)


def one_life(job):
    """By the other implementation, in a process of its own."""
    import sys
    sys.path[:0] = [str(ROOT/"src")]
    from fluctlight import forgetting_second
    tape, how = job
    return forgetting_second.live(tape, **how)


def second(folder, part, units):
    """Every life of the first units, by the implementation written from the plan alone. A short life must be that of the run, from birth to the end.
    In a long one rounding grows about tenfold in 75 to 100 slots: the run (float32) is compared over 200 slots, the float64 reference of the run over 800, and beyond that
    only how many lives still make the same choices to the end is told."""
    from multiprocessing import get_context
    e = experiment()
    m = e.m
    words = dict(task=("periods", "free"), points=("G", "B", "D", "I", "J", None, "L", "W"), erase=("real", "sham", "none"), cue=("none", "match", "coin", "sure"), mind=("learned", "never", "always", "rule"),
                 world=("still", "by period", "by slot"))
    s, ways = json.loads((folder/"summary.json").read_text()), e.WAYS[part]()
    z, slots, jobs = e.draw(s["seed_base"]+np.arange(units), part), s["slots"], []
    for u in range(units):
        for w in ways.values():
            how = {k: v[w[k]] for k, v in words.items()}
            if w["points"] == m.FIXED:
                how["points"] = ("pays keeping", "pays erasing")[w["favoured"]]
            how |= {k: float(np.float32(w[k])) for k in ("beta", "alpha", "h", "left", "pace")}
            jobs.append(({k: v[u] for k, v in z.items()}, dict(how, taught=bool(w["taught"]), first=None if w["first"] < 0 else w["first"], tests=w["tests"], reset=bool(w["reset"]), habit=bool(w["habit"]))))
    with get_context("spawn").Pool(4) as pool:
        lives = pool.map(one_life, jobs, chunksize=max(1, len(jobs)//32))
    r, _, full = e.go(z, m.stack(list(ways.values())), True)
    flat = lambda v: np.asarray(v).reshape(len(jobs), *np.shape(v)[2:])
    run = {k: flat(v) for k, v in dict(full, **{k: r[k] for k in ("g", "w", "stock", "fell", "lost")}).items()}
    sides, worst, ends = [("run", run, min(slots, 200))], {}, 0
    if slots > 200:
        q = e.follow(z, list(ways.values()), units)
        sides.append(("reference", q, 800))
        ends = sum(np.array_equal(a["g"], b) for a, b in zip(lives, q["g"]))
    for side, those, stop in sides:
        for i, (q, (_, how)) in enumerate(zip(lives, jobs)):
            assert np.array_equal(q["g"][:stop], those["g"][i, :stop]), (part, side, list(ways)[i % len(ways)], i//len(ways))
            drawn = (q["kit"][:stop] >= 0) & (how["mind"] == "learned")     # elsewhere it writes 1 for the only answer that is open
            pairs = [("chance", q["chance"][:stop][drawn], those["chance"][i, :stop][drawn]), ("point", q["point"][:stop], those["point"][i, :stop]), ("error", q["e"][:stop], those["e"][i, :stop])]
            if stop == slots:
                pairs += [("w", q["w"], those["w"][i]), ("stock", q["body"]+q["reserve"], those["stock"][i]), ("fell", q["fell"], those["fell"][i]), ("lost", q["lost"], those["lost"][i])]
            for k, x, y in pairs:
                assert np.size(x) or how["mind"] != "learned"
                worst[side, k] = max(worst.get((side, k), 0.), float(np.abs(np.asarray(x, float)-y).max(initial=0.)))
    assert all(v < (1e-4 if side == "reference" else 5e-3) for (side, k), v in worst.items()), worst
    for side, _, stop in sides:
        print(f"  second implementation, {part}: {len(jobs)} lives against the {side}, first {stop} of {slots} slots, all choices the same{f' ({ends} lives to the very end)' if side == 'reference' else ''}; "
              f"largest differences {({k: float(f'{v:.1e}') for (at, k), v in worst.items() if at == side})}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT/"docs/results/forgetting")
    parser.add_argument("--stage", default="confirm")
    parser.add_argument("--part", choices=tuple(PARTS))
    parser.add_argument("--run", type=Path, help="one folder of runs/ instead of the archive (with --part)")
    parser.add_argument("--choices", action="store_true")
    parser.add_argument("--replay", type=int, default=0)
    parser.add_argument("--second", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="the smallest record, and 64 units from their choices")
    o = parser.parse_args()
    for name in [o.part] if o.part else ["plain"] if o.dry_run else PARTS:
        d = o.run or o.root/name/o.stage
        if not (o.second or o.replay or o.choices) or o.dry_run:
            recount(d, name)
        if o.choices or o.dry_run:
            choices(d, name, 64 if o.dry_run else None)
        if o.replay:
            replay(d, name, o.replay)
        if o.second:
            second(d, name, o.second)
    print("all checks passed")
