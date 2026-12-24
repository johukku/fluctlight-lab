"""Scores for experiments 22, 22B and the second look at 21C. float64 NumPy; imports no model code."""
import itertools

import numpy as np

from fluctlight.anomaly_worlds import WORLDS, chance, shapes
from fluctlight.durable_stats import describe, resample, verdict, z_value
from fluctlight.nutrient_stats import require

ONE = 46.                                                   # one percent of a life's standard food (4096 rooms)
BRANCHES = ("own", "buy", "skip", "late", "fake", "free")
OWN, BUY, SKIP, LATE, FAKE, FREE = range(6)
A, B, C = range(3)


def rows(x, names, limits, tests, seed=22):
    """One row per inequality; the interval of the table and one from drawing units again must be read together."""
    x, z = np.asarray(x, float), z_value(tests)
    low, high = resample(x, tests, seed=seed)
    out = []
    for i, n in enumerate(names):
        r = dict(describe(x[:, i], z), name=n, limit=limits[i], resampled=[float(low[i]), float(high[i])])
        r["verdict"] = judge(r["lower"], r["upper"], limits[i]) if r["sd"] > 0 else "hold"
        r["resampled_verdict"] = judge(low[i], high[i], limits[i]) if r["sd"] > 0 else "hold"
        out.append(r)
    return out


def judge(low, high, limit):
    """limit: a number to exceed, or a pair to stay inside of."""
    if np.ndim(limit):
        a, b = limit
        return "support" if a < low and high < b else "reject" if low > b or high < a else "hold"
    return verdict(dict(lower=low, upper=high), limit)


def items(table, groups):
    """An item is supported only if all of its inequalities are; one that is rejected is enough to reject it."""
    out = {}
    for name, at in groups.items():
        v = [table[i]["verdict"] for i in at]
        out[name] = "support" if set(v) == {"support"} else "reject" if "reject" in v else "hold"
    return out


def smooth(x, f, step=1e-6):
    """A smooth function of column means, and what each unit adds to it (its influence): mean over units = f(means)."""
    m = x.mean(0)
    grad = np.array([(f(m+d)-f(m-d))/(2*h) for h, d in ((h, h*np.eye(len(m))[i]) for i, h in enumerate(np.maximum(np.abs(m), 1e-3)*step))])
    return f(m)+(x-m)@grad


def frequency():
    """[world, (neither, one, two)]: how often a day begins after each shape, exactly."""
    all_ = np.array(list(itertools.product([1, -1], repeat=4)))
    one, two = shapes(*all_.T)
    kind = np.where(one, 1, np.where(two, 2, 0))
    like = np.stack([chance(all_, w)[1] for w in range(3)])
    return np.stack([like[:, kind == k].sum(1) for k in range(3)], 1)


# ---- the second look at 21C ----

NAMES_R = tuple(f"P{i+1} cut: {w} after {k}" for i, (k, w) in enumerate((k, w) for k in ("one", "two") for w in WORLDS))+(
    "P7 cut: own - latest > 0", "P8 cut: own - latest > 46", "P9 gain with the point - gain without", "P10 alive: cut - passed, latest",
    "P11 alive: cut - passed, own")
LIMITS_R = (0.,)*7+(ONE, ONE, 0., 0.)
RIGHT = np.array([[-1, 1, 1], [1, 1, -1]])                  # the right sign of the weight after one and after two


def recheck(weights, gain, alive):
    """weights: [unit, world, (one, two)] with the point cut; gain, alive: {(name, passed): [unit, world]}."""
    signs = np.concatenate([weights[..., k]*RIGHT[k] for k in range(2)], 1)
    cut, passed = ((gain["own", p]-gain["latest", p]).mean(1) for p in (0, 1))
    live = [(alive[k, 0].astype(float)-alive[k, 1]).mean(1) for k in ("latest", "own")]
    return np.concatenate([signs, np.stack([cut, cut, passed-cut, *live], 1)], 1)


def table_r(x):
    t = rows(x, NAMES_R, LIMITS_R, len(NAMES_R))
    r = t[8]
    r["same_for_practice"] = judge(r["lower"], r["upper"], (-ONE, ONE))
    return t


# ---- 22 ----

RULES = dict(never=(0, 0), one=(1, 0), two=(0, 1), always=(1, 1))
NAMES = ("1 B one: goes to the new side", "1 C one: goes to the new side", "2 d(B one) > 0", "2 d(C one) < 0", "2 d(B two) > 0", "2 d(C two) > 0",
         "3 q(B one) - q(C one)", "3 the same minus after two", "4 own - same number at random", *(f"5 own - {k}" for k in RULES),
         "6 told before - told after", "7 a life: own - best fixed rule")
LIMITS = (0., 0., 0., 0., 0., 0., .02, .02, 0., .005, .005, .005, .005, 0., 0.)
HALF = (None, None, .01, .01, .01, .01, .01, .01, .0025, .0025, .0025, .0025, .0025, .01, 23.)   # .0025 throughout in the original plan
GROUPS = {"1": (0, 1), "2": (2, 3), "3": (6, 7), "4": (8,), "5": (9, 10, 11, 12), "6": (13,), "7": (14,)}


def fifteen(q, y, went, life):
    """q, went: [unit, world, (one, two)]; y: net gain [unit, world, (one, two), branch]; life: [unit]."""
    d = y[..., BUY]-y[..., SKIP]
    own = (q*d)[:, B:].mean((1, 2))
    timing = ((q[..., 0]-q[..., 1])*(d[..., 0]-d[..., 1])/4)[:, B:].mean(1)
    gap = q[:, B]-q[:, C]
    early = y[..., BUY]-y[..., LATE]
    return np.stack([went[:, B, 0], went[:, C, 0], d[:, B, 0], -d[:, C, 0], d[:, B, 1], d[:, C, 1], gap[:, 0], gap[:, 0]-gap[:, 1], timing,
                     *(own-(d*np.array(r))[:, B:].mean((1, 2)) for r in RULES.values()),
                     (early[:, B, 0]+early[:, B, 1]+early[:, C, 1])/3, life], 1)


def units(x, usable, block=1024, low=8192, high=65536):
    """The planned formula: (z SD / half width)^2, for the units that can be used; a life counts for every unit."""
    z, sd, share = z_value(len(NAMES)), x[usable].std(0, ddof=1), usable.mean()
    sd[14] = x[:, 14].std(ddof=1)
    need = [0. if h is None else float((z*s/h)**2/(1 if i == 14 else share)) for i, (s, h) in enumerate(zip(sd, HALF))]
    return dict(need=need, sd=sd.tolist(), units=int(np.clip(np.ceil(max(need)/block)*block, low, high)), capped=max(need) > high)


# ---- whole lives, 22 and 22B ----

def started(alive):
    """Days that began with a living individual."""
    return np.concatenate([np.ones_like(alive[..., :1]), alive[..., :-1]], -1)


def sound(r, per):
    """What holds in every life, whatever shape it was compiled in: nothing happens after death, and rooms fill days."""
    on = started(r["alive"])
    require(not (r["alive"] & ~on).any(), "someone came back from death")
    require(not any(r[k][~on].any() for k in ("food", "paid", "hope")), "something happened after death")
    require(np.array_equal(-(-r["rooms"]//per), on.sum(-1)), "the rooms of a life do not fill its days")
    return on


def curve(r, block):
    """Chance of paying by age and shape, over the living: sums and counts, [world, condition, block, shape]."""
    p, on = 1/(1+np.exp(-np.clip(r["hope"].astype(float), -50, 50))), started(r["alive"])
    out = []
    for k in range(3):
        at = on & (r["kind"] == k)
        cut = lambda v: v.reshape(*v.shape[:-1], -1, block).sum((0, -1))
        out.append(np.stack([cut(p*at), cut(at.astype(float))]))
    return np.stack(out, -1)


# ---- 22B ----

NAMES_B = ("H1 trace: a check is worth its price", "H2 trace, useful: Q < .5", "H3 reflect, useful: Q > .5", "H4 reflect, useless: Q < .5",
           "H5 surprise, useless: Q > .5", "H6 telling apart: reflect - trace", "H7 telling apart: surprise", "H8 useful: surprise - progress",
           "H9 surprise: B one - C one", "H9 surprise: minus after two", "H10 reflect: B one - C one", "H10 reflect: minus after two",
           "H11 trace: felt / true", "H12 reflect: felt / true", "H13 a life, both cues: reflect - trace", "H14 a life, useless: trace - surprise",
           "H15 a life, useful: always - trace")
LIMITS_B = (0., 0., 0., 0., 0., .1, (-.1, .1), .1, .02, .02, .02, .02, (.1, .2), (.7, 1.3), 0., 0., ONE)
GROUPS_B = {f"H{i+1}": at for i, at in enumerate(((0,), (1,), (2,), (3,), (4,), (5,), (6,), (7,), (8, 9), (10, 11), (12,), (13,), (14,), (15,), (16,)))}


def crossing(felt, prices):
    """The price at which the lesson turns from buy to do not buy (felt falls with the price).

    Kept only to reproduce the published 22B: without a turn inside the prices it draws the last two points on.
    New work uses habit_stats.turning, which then gives no number.
    """
    i = int(np.clip(np.searchsorted(-felt, 0.)-1, 0, len(prices)-2))
    return prices[i]+(prices[i+1]-prices[i])*felt[i]/(felt[i]-felt[i+1])


def felt_share(felt, true, prices):
    """felt: [unit, price], true: [unit] value of a free check. Per unit influence on (turning price / true value)."""
    x = np.concatenate([felt, true[:, None]], 1)
    return smooth(x, lambda m: crossing(m[:-1], prices)/m[-1])


def overall(q):
    """Chance of paying over shapes (as often as they come) and worlds. q: [..., world, shape]"""
    return (q*frequency()).sum(-1).mean(-1)


def seventeen(q, net, profit):
    """q: {(name, cue): [unit, world, shape]}, net: {...: [unit, world]}; cue 1 useful, 0 useless. Without H11 and H12."""
    over = {k: overall(v) for k, v in q.items()}
    apart = {k: over[k, 1]-over[k, 0] for k in ("trace", "reflect", "surprise")}
    gap = lambda v: v[:, B]-v[:, C]
    fits = [f for k in ("surprise", "reflect") for g in (gap(q[k, 1]),) for f in (g[:, 1], g[:, 1]-g[:, 2])]
    a = [.5-over["trace", 1], over["reflect", 1]-.5, .5-over["reflect", 0], over["surprise", 0]-.5, apart["reflect"]-apart["trace"],
         apart["surprise"], over["surprise", 1]-over["progress", 1], *fits]
    life = [sum((net["reflect", c]-net["trace", c]).mean(1) for c in (0, 1))/2, (net["trace", 0]-net["surprise", 0]).mean(1),
            (net["always", 1]-net["trace", 1]).mean(1)]
    return profit, np.stack(a, 1), np.stack(life, 1)


def table_b(profit, a, life, shares):
    """The columns have different numbers of units: profit and shares come from the individuals that were copied."""
    n = len(NAMES_B)
    parts = [(profit[:, None], (0,)), (a, range(1, 12)), (shares, (12, 13)), (life, (14, 15, 16))]
    return [r for x, at in parts for r in rows(x, [NAMES_B[i] for i in at], [LIMITS_B[i] for i in at], n)]
