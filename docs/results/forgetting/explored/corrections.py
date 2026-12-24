"""Numbers behind the corrections in 14.9 of docs/experiments/phase1-forgetting-execution.md. No learning individuals; NumPy only.

1  25C, 25F: error after the first lesson of a period for the fixed answers, in the long run, from the first two moments of the forecast; where erasing on a mismatch breaks even.
2  Points per slot of fixed ways to go round under G in a world that stands still, by simulation.
3  What I and J pay for dropping a forecast, in the world of 25D that turns round.
"""
import sys

import numpy as np

HINT_FITS = .9                                              # the hint follows the rule


def first_moments(h, mind, periods=4000):
    """y: forecast times the rule in force. Carries probability, mean and second moment through periods of eight lessons."""
    mean, square, total = 0., 0., 0.
    for k in range(periods):
        y, y2 = (1-2*h)*mean, square                        # after the turn
        if mind == "never":
            pass
        elif mind == "always":
            y, y2 = 0., 0.
        out = (9*y2+6*.8*y+1)/16-1.6*(3*y+.8)/4+.64
        for _ in range(8):
            y, y2 = (3*y+.8)/4, (9*y2+4.8*y+1)/16
        mean, square = y, y2
        total += out*(k >= periods//2)
    return total/(periods//2)


def simulate(h, mind, n, periods, seed):
    """The same by drawing, also for the rule that erases when the hint does not fit the sign of the forecast."""
    rng, x, total = np.random.default_rng(seed), np.zeros(n), np.zeros(n)
    for k in range(periods):
        x = np.where(rng.random(n) < h, -x, x)              # x: forecast times the rule in force
        fits = np.where(x == 0, rng.random(n) < .5, (x > 0) == (rng.random(n) < HINT_FITS))
        if mind == "always":
            x = np.zeros(n)
        elif mind == "rule":
            x = np.where(fits, x, 0.)
        for i in range(8):
            x = .75*x+.25*np.where(rng.random(n) < .1, -1, 1)
            if i == 0 and k >= 20:
                total += (x-.8)**2
    r = total/(periods-20)
    return r.mean(), r.std(ddof=1)/n**.5


def cycle(when, n, slots, seed):
    """Points per slot under G. when(x, lessons since erasing, was the last example an exception, coin): erase now?"""
    rng, x, since, slip, total = np.random.default_rng(seed), np.zeros(n), np.zeros(n, int), np.zeros(n, bool), np.zeros(n)
    for t in range(slots):
        go = when(x, since, slip, rng.random(n))
        v, z = (np.where(rng.random(n) < .1, -1, 1) for _ in range(2))
        new = np.where(go, 0., .75*x+.25*z)
        total += np.where(go, 0., ((v-x)**2-(v-new)**2)/3)*(t >= 50)
        x, since, slip = new, np.where(go, 0, since+1), np.where(go, False, z < 0)
    r = total/(slots-50)
    return f"{r.mean():.4f}+-{1.96*r.std(ddof=1)/n**.5:.4f}"


def dropping(n, slots, seed, h=1/32):
    """Individuals that choose lesson, erasing or rest evenly. Mean pay of I and J for erasing a forecast of the wrong sign, before and after the first lesson under the new rule."""
    rng = np.random.default_rng(seed)
    x, old_v, fresh, sums = np.zeros(n), np.ones(n), np.zeros(n, bool), {(w, k): [] for w in (True, False) for k in "IJ"}
    for _ in range(slots):
        turn = rng.random(n) < h
        x, old_v, fresh = np.where(turn, -x, x), np.where(turn, -old_v, old_v), np.where(turn, True, fresh)      # all in terms of the rule in force; fresh: no lesson since the turn
        v, z = (np.where(rng.random(n) < .1, -1, 1) for _ in range(2))
        g = rng.integers(0, 3, n)
        for w in (True, False):
            on = (g == 1) & (x < 0) & (fresh == w)
            for k, judge in (("I", v), ("J", old_v)):
                sums[w, k].append((((judge-x)**2-judge**2)/3)[on])
        x, old_v, fresh = np.where(g == 1, 0., np.where(g == 0, .75*x+.25*z, x)), np.where(g == 0, v, old_v), fresh & (g != 0)
    return {a: np.concatenate(b) for a, b in sums.items()}


if __name__ == "__main__":
    n = 2_000 if "--dry-run" in sys.argv else 40_000
    print("1  error after the first lesson, long run")
    for name, h in (("1/2", 1/2), ("1/28", 1/28), ("1/31.4", 1/31.4), ("1/32", 1/32), ("1/64", 1/64)):
        keep, wipe = first_moments(h, "never"), first_moments(h, "always")
        (a, b), (c, d) = simulate(h, "rule", n, 220, 1), simulate(h, "never", n, 220, 1)
        print(f"   turns with chance {name}: always keep {keep:.4f} (drawn {c:.4f}+-{1.96*d:.4f}), always erase {wipe:.4f}, erase on a mismatch {a:.4f}+-{1.96*b:.4f}, mismatch - keep {a-keep:+.4f}")
    print("2  points per slot under G")
    ways = {"erase after 1 lesson": lambda x, k, s, c: k == 1, "erase after 2 lessons": lambda x, k, s, c: k == 2, "erase after 3 lessons": lambda x, k, s, c: k == 3,
            "erase after one lawful lesson, go on after an exception (cannot be told apart by the individual)": lambda x, k, s, c: (k > 0) & ~s & (x > 0), "erase as soon as |forecast| >= 0.5": lambda x, k, s, c: np.abs(x) >= .5}
    ways.update({f"erase with chance {q}, else a lesson": (lambda x, k, s, c, q=q: c < q) for q in (.3, .35, .4, .45, .5)})
    for i, (name, f) in enumerate(ways.items()):
        print(f"   {name}: {cycle(f, n, 450, 10+i)}")
    print("3  pay for erasing a forecast of the wrong sign, world that turns with 1/32")
    r = dropping(n, 192, 30)
    for w, text in ((True, "no lesson since the turn"), (False, "after a lesson under the new rule")):
        a, b = r[w, "I"], r[w, "J"]
        print(f"   {text}: I {a.mean():+.3f}, J {b.mean():+.3f} ({len(a)} erasings, {len(a)/(len(r[True, 'I'])+len(r[False, 'I'])):.0%})")
