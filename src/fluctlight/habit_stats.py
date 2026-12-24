"""Scores for experiments 23, 23P, 23B, 23S, 23C and the price test. float64 NumPy; imports no model code."""
import math

import numpy as np

from fluctlight.checking_stats import frequency, items, judge, rows   # noqa: F401 (used by exp23.py)
from fluctlight.durable_stats import describe, z_value
from fluctlight.nutrient_stats import require

PT = .005                                                    # half a percentage point of survival


# ---- where a lesson turns from buy to do not buy ----

def turning(y, prices):
    """The one price, inside the tested range, at which y goes from above to below 0. Otherwise the reason why there is none."""
    y, prices = np.asarray(y, float), np.asarray(prices, float)
    require(len(y) == len(prices) > 1 and (np.diff(prices) > 0).all(), "prices must rise")
    if not np.isfinite(y).all():
        return dict(status="missing", price=None)
    s = np.sign(y)
    if not s.any() or ((s[1:] == 0) & (s[:-1] == 0)).any():
        return dict(status="flat", price=None)
    if s[0] == 0 or s[-1] == 0:
        return dict(status="edge", price=None)
    t = s[s != 0]
    turns = np.flatnonzero(t[1:] != t[:-1])
    touch = any(s[i] == 0 and s[i-1] == s[i+1] for i in range(1, len(s)-1))
    if len(turns) == 0:
        return dict(status="touch" if touch else "none", price=None)
    if len(turns) > 1 or touch:
        return dict(status="several", price=None)
    if t[0] < 0:
        return dict(status="rising", price=None)
    if (s == 0).any():
        return dict(status="inside", price=float(prices[int(np.flatnonzero(s == 0)[0])]))
    i = int(np.flatnonzero(s < 0)[0])-1
    return dict(status="inside", price=float(prices[i]+(prices[i+1]-prices[i])*y[i]/(y[i]-y[i+1])))


def share(felt, value, prices, tests, limits):
    """felt: [unit, price], value: [unit]. Simultaneous intervals on both sides of the turn give a range for price / value."""
    z = z_value(tests)
    m, h = felt.mean(0), z*felt.std(0, ddof=1)/np.sqrt(len(felt))
    v, k = float(value.mean()), float(z*value.std(ddof=1)/np.sqrt(len(value)))
    out = dict(turning(m, prices), value=v, value_low=v-k, value_high=v+k, units=len(felt), limits=list(limits), verdict="hold")
    out.update(mean=m.tolist(), half=h.tolist())
    over, under = np.flatnonzero(m-h > 0), np.flatnonzero(m+h < 0)
    if out["status"] != "inside" or v-k <= 0 or not len(over) or not len(under) or over[-1] > under[0]:
        return out
    a, b = float(prices[over[-1]]), float(prices[under[0]])
    out.update(between=[a, b], ratio=out["price"]/v, lower=a/(v+k), upper=b/(v-k))
    out["verdict"] = judge(out["lower"], out["upper"], tuple(limits))
    return out


def insurance(body, square):
    """Lesson of a day from the bodies at night (last axis: buy, skip): the part of the mean body and the part of its spread."""
    lack = lambda b: (1-b/10)**2
    b, v = body, square-body**2
    return lack(b[..., 1])-lack(b[..., 0]), (v[..., 1]-v[..., 0])/100


# ---- shares of worlds ----

def region(useful, useless, tests):
    """Gains over every rival, [unit, rival], in the two kinds of world. For which share p of useful worlds do all lines lie above 0?"""
    z = z_value(tests)
    ends = [(x.mean(0), z*x.std(0, ddof=1)/np.sqrt(len(x))) for x in (np.asarray(useful, float), np.asarray(useless, float))]
    (u, hu), (n, hn) = ends
    low, high = above(u-hu, n-hn), above(u+hu, n+hn)
    return dict(sure=low, possible=high, point=above(u, n), verdict="support" if low else "hold" if high else "reject",
                useful=[u.tolist(), hu.tolist()], useless=[n.tolist(), hn.tolist()])


def above(u, n):
    """Shares p in [0, 1] with p u + (1-p) n > 0 for all columns, as [from, to]; None if there are none."""
    a, b = 0., 1.
    for x, y in zip(u, n):
        if x == y:
            if y <= 0:
                return None
        elif x > y:
            a = max(a, -y/(x-y))
        else:
            b = min(b, y/(y-x))
    return [float(a), float(b)] if a < b else None


# ---- items ----

ITEMS = dict(
    main=(("1 U: alive on day 48, R90 - R50", PT), ("2 N: the same, turned round", PT), ("3 U: alive on day 96, early - late", 0.), ("4 N: the same, turned round", 0.),
          ("5 N: food, R90 - F90", 0.), ("6 half and half: R90 - F90", 0.), ("6 R90 - R50", 0.), ("6 R90 - best constant", 0.), ("6 R90 - best rule by age", 0.)),
    poor=(("P1 born as usual: alive on day 48, F90 - F50", PT), ("P2 born rich: the same", (-PT, PT)), ("P3 poor on day 49: alive on day 96, late - F50", (-PT, PT)),
          ("P4 F50: deaths by day 48 - deaths in the 48 days after", PT)),
    switch=(("B1 raised with U: Q, stays - turns useless", .02), ("B2 raised with N: Q, turns useful - stays", .02), ("B3 U to N: food after, learning - stopped", 0.),
            ("B4 N to U: food after, learning - stopped", 0.), ("B5 U to N: Q falls", 0.), ("B6 N to U: Q rises", 0.), ("B7 four paths: food after, learning - best rule by age", 0.)),
    sated=(("S1 R90, N: Q, as usual - hungry", .02), ("S2 R90, U to N: the same", .02), ("S3 R50, N: the same", .02)),
    read=(("R1 N to U, given the reading: Q rises", 0.), ("R2 given the reading: Q, turns useful - stays", .02), ("R3 N to U: food after, given the reading - as usual", 0.)),
    audit=(("C1 half and half: W - never", 0.), ("C2 W - best rule by age", 0.), ("C3 W - R90", 0.), ("C4 W - A", 0.), ("C5 A - never", 0.), ("C6 with slips: W - never", 0.),
           ("C7 with slips: A - W", 0.), ("C8 N to U: Q, A - W", .1), ("C9 U: W - W told by a coin", 0.), ("C10 A: Q, useful - other series", .1),
           ("C11 surprise: the same", (-.1, .1)), ("C12 progress: other series - useful", -.1)))
GROUPS = dict(main={"1": (0,), "2": (1,), "3": (2,), "4": (3,), "5": (4,), "6": (5, 6, 7, 8)})
HALF = dict(main=(.003,)*4+(15.,)*5, poor=(.003,)*4, switch=(.01, .01, 15., 15., .01, .01, 15.), sated=(.01,)*3, read=(.01, .01, 15.), audit=(15.,)*7+(.01, 15.)+(.01,)*3)


def at_most(k, n, tail):
    """Exact upper bound (Clopper-Pearson) for a share, k of n seen: the share at which k or fewer has the chance `tail`."""
    logs = [math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1) for i in range(k+1)]
    a, b = k/n, 1.
    for _ in range(60):
        p = (a+b)/2
        if p in (a, b):
            break
        seen = sum(math.exp(c+i*math.log(p)+(n-i)*math.log1p(-p)) for i, c in enumerate(logs))
        a, b = (p, b) if seen > tail else (a, p)
    return b


def table(family, x):
    """Items that ask for no difference in survival are judged by the wider of two intervals. The second needs no spread:
    a unit differs by at most 1, so the mean cannot be further from 0 than the share of units that differ at all."""
    names, limits = zip(*ITEMS[family])
    out = rows(np.stack(x, 1), names, limits, len(names), seed=23)
    for r, v in zip(out, x):
        if family == "poor" and isinstance(r["limit"], tuple):
            k = int((v != 0).sum())
            u = at_most(k, len(v), .025/len(names)) if k < .05*len(v) else 1.
            r.update(differ=k, bound=u, lower=min(r["lower"], -u), upper=max(r["upper"], u))
            r["verdict"] = r["resampled_verdict"] = judge(r["lower"], r["upper"], r["limit"])
    return out


def judged(family, t):
    return items(t, GROUPS.get(family) or {r["name"].split()[0]: (i,) for i, r in enumerate(t)})


def units(families, low=8192, high=16384, block=1024):
    """(z SD / half width)^2 for every inequality; families: {name: rows}."""
    need = {f"{k} {r['name']}": float((z_value(len(t))*r["sd"]/h)**2) for k, t in families.items() for r, h in zip(t, HALF[k])}
    top = max(need.values())
    return dict(need=need, units=int(np.clip(np.ceil(top/block)*block, low, high)), capped=top > high)


class Lives:
    """Totals of whole lives by name: food, fee (in sixteenths), last day alive, and the same up to day 48."""

    def __init__(self, a, names):
        self.a, self.at = a, {n: i for i, n in enumerate(names)}

    def get(self, key, name):
        return self.a[key][:, :, self.at[name]].astype(float)

    def net(self, name, after=False):
        return ((self.get("food", name)-self.get("food48", name)*after)/8-(self.get("fee", name)-self.get("fee48", name)*after)/16).mean(1)

    def alive(self, name, day):
        return (self.get("last", name) >= day).mean(1)

    def q(self, name):
        return self.get("q", name).mean(1)


NEVER = "F0"


def cued(k, cue):
    return NEVER if k == NEVER else f"{k}|{cue}"


def mixed(v, k, cues=("U", "N")):
    return sum(v.net(cued(k, c)) for c in cues)/len(cues)


def nine(v, constant, by_age):
    d = lambda c, day, p, o: v.alive(f"{p}|{c}", day)-v.alive(f"{o}|{c}", day)
    r = mixed(v, "R90")
    return [d("U", 48, "R90", "R50"), -d("N", 48, "R90", "R50"), d("U", 96, "90-50", "50-90-50"), -d("N", 96, "90-50", "50-90-50"),
            v.net("R90|N")-v.net("F90|N"), *(r-mixed(v, k) for k in ("F90", "R50", constant, by_age))]


def poor(v):
    d = lambda p, o, day: v.alive(p+"|U", day)-v.alive(o+"|U", day)
    one, two = v.alive("shock F50|U", 48), v.alive("shock F50|U", 96)
    return [d("F90", "F50", 48), d("rich F90", "rich F50", 48), d("shock 50-90-50", "shock F50", 96), (1-one)-(one-two)]


def seven(v, gap, then):
    """gap: {name: [unit]} differences of Q on the last common day."""
    paths = ("UU", "NN", "UN", "NU")
    return [gap["UU-UN"], gap["NU-NN"], v.net("R90|UN", True)-v.net("R90 stop|UN", True), v.net("R90|NU", True)-v.net("R90 stop|NU", True), gap["fall UN"], gap["rise NU"],
            sum(v.net("R90|"+p, True)-v.net(f"{then}|{p}", True) for p in paths)/4]


def twelve(v, by_age):
    w, a = mixed(v, "W"), mixed(v, "A")
    slips = lambda k: mixed(v, k, ("M", "N"))
    return [w-v.net(NEVER), w-mixed(v, by_age), w-mixed(v, "R90"), w-a, a-v.net(NEVER), slips("W")-v.net(NEVER), slips("A")-slips("W"),
            v.q("A|NU")-v.q("W|NU"), v.net("W|U")-v.net("sham W|U"), v.q("A|U")-v.q("A|D"), v.q("surprise|U")-v.q("surprise|D"), v.q("progress|D")-v.q("progress|U")]


def summary(x):
    return describe(x, 1.96)
