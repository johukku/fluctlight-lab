"""Scores for experiments 21, 21B and 21C. float64 NumPy; imports no model code."""
import numpy as np

from fluctlight.anomaly_worlds import RIGHT
from fluctlight.durable_stats import describe, ratio, resample, verdict, z_value   # noqa: F401 (shared with exp21.py)

LIMITS = (.5, .5, .5, .5, 0., .001, 0., 0.)
HALF = (.015, .015, .015, .015, .002, .00075, .00075, .00075)
LIMITS_B = (.5, .5, 0., .001, 0.)
FAMILY_B = 6                                                # these five and the agreement with the true signs
ONE = 46.                                                   # one percent of 64 periods of standard food
NAMES = ("M A one: hold", "M B one: change", "M A two: change", "M B two: change", "M one: matched - best shared action",
         "N two tokens - best simple", "N two tokens - exchanged", "N two tokens - one token")
NAMES_B = ("M C one: change", "M C two: hold", "N two tokens - one token (A,B,C)", "N two tokens - best simple (A,B,C)",
           "M one: matched - best shared action chosen beforehand")


def choose(way, guess, coin):
    """1 = let the point through. way: +1 if the point draws toward the first-rich place; guess: next sign."""
    s = way*guess
    return np.where(s > 0, 1, np.where(s < 0, 0, coin)).astype(np.int8)


def taken(y, act):
    """y: [..., (off, on)]"""
    return np.where(act == 1, y[..., 1], y[..., 0])


def expected(food, chance):
    """Food [..., (on, off), (+, -)] weighted by the true chance of + -> [..., (off, on)]."""
    p = np.asarray(chance)[..., None]
    y = p*food[..., 0]+(1-p)*food[..., 1]
    return y[..., ::-1]


def fair(guess, sign, usable):
    """Did it guess `sign`? A coin or an unusable token counts one half."""
    return np.where(usable, np.where(guess == 0, .5, guess == sign), .5)


def lab(guess, act, y, usable, old, ahead):
    """M. guess, act: [unit, token's world, ending]; y: [unit, world, ending, (off, on)]; old: sign before the anomaly.

    ahead: the same food by formula, known before any future. The planned upper bound takes the better of two noisy
    means afterwards and so also collects their noise; the fair opponent picks one action for both worlds beforehand.
    """
    hold = fair(guess, old, usable)
    after = lambda w, first: hold[:, w, first:first+2].mean(-1)
    out = [after(0, 0), 1-after(1, 0), 1-after(0, 2), 1-after(1, 2)]
    pair = usable[:, 0, :2] & usable[:, 1, :2]
    matched = (taken(y[:, 0, :2], act[:, 0, :2])+taken(y[:, 1, :2], act[:, 1, :2]))/2
    shared = (y[:, 0, :2]+y[:, 1, :2]).max(-1)/2
    out.append(np.where(pair, matched-shared, 0.).mean(-1))
    same = ((ahead[:, 0, :2, 1]-ahead[:, 0, :2, 0])+(ahead[:, 1, :2, 1]-ahead[:, 1, :2, 0]) > 0).astype(int)
    fair_one = np.where(pair, matched-(taken(y[:, 0, :2], same)+taken(y[:, 1, :2], same))/2, 0.).mean(-1)
    return np.stack(out, 1), np.stack([1-after(2, 0), after(2, 2)], 1), fair_one


def home(y, two, one, simple, other):
    """N. Every argument [unit, world]: food taken by each rule."""
    a = np.stack([(two-simple[0])[:, :2].mean(1), (two-other)[:, :2].mean(1), (two-one)[:, :2].mean(1)], 1)
    b = np.stack([(two-one).mean(1), (two-simple[1]).mean(1)], 1)
    return a, b


def table(x, names, limits, tests=None):
    z = z_value(tests or len(names))
    low, high = resample(x, tests or len(names), seed=21)
    rows = [dict(describe(x[:, i], z, limits[i]), name=n, resampled=[float(low[i]), float(high[i])]) for i, n in enumerate(names)]
    for r in rows:
        r["resampled_verdict"] = verdict(dict(lower=r["resampled"][0], upper=r["resampled"][1]), r["limit"])
    return rows


def units(x, block=1024, low=8192, high=32768):
    """Confirmation size from the development spread of the eight columns."""
    raw = float(((1.2*z_value(8)*x.std(0, ddof=1)/np.array(HALF))**2).max())
    return dict(sd=x.std(0, ddof=1).tolist(), raw=raw, units=int(np.clip(np.ceil(raw/block)*block, low, high)), capped=raw > high)


# ---- 21C ----

SHAPES = tuple(f"C{i+1} {w} after {n}: {'hold' if RIGHT[j, k] > 0 else 'change'}" for i, (k, n, j, w) in enumerate(
    (k, n, j, w) for k, n in enumerate(("one", "two")) for j, w in enumerate("ABC")))
NAMES_C = (*SHAPES, "C7 own - latest", "C8 own - sham", "C9 own - exchanged", "C10 today - odds", "C11 own_today - today (1)",
           "C12 own_today - today (32)", "C13 odds - best")


def learned(weights, total, kept):
    """weights: final (one, two) weights [unit, world, 2]; total: lifetime food {condition: [unit, world]}; kept: [unit]."""
    sign = np.concatenate([-RIGHT[:, 0]*weights[..., 0], -RIGHT[:, 1]*weights[..., 1]], 1)      # + = the right stance
    gap = lambda a, b: (total[a]-total[b]).mean(1)
    return np.concatenate([sign, np.stack([gap("own", "latest"), gap("own", "sham"), kept, gap("today", "odds"),
                                           gap("own_today", "today"), gap("own_today_32", "today_32"), gap("odds", "best")], 1)], 1)


def table_c(x):
    limits = [0.]*6+[ONE, 0., 0., ONE, None, ONE, 0.]
    rows = table(x, NAMES_C, [0. if v is None else v for v in limits])
    r = rows[10]                                            # the one test of "no difference that matters"
    for low, high, key in ((r["lower"], r["upper"], "verdict"), (*r["resampled"], "resampled_verdict")):
        r[key] = "support" if -ONE < low and high < ONE else "reject" if low > ONE or high < -ONE else "hold"
    r["limit"] = [-ONE, ONE]
    return rows
