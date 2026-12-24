"""Four small calculations about the trace of the learning rule, for sections 14.4, 14.9 and 14.10 of docs/experiments/phase1-forgetting-execution.md
and section 31 of THEORY. No life is run.

1  where a loss of 1 pushes the weights of lesson, erasing and rest, by the slot in which it arrives
2  the share of erasing at which G pushes lesson and erasing equally, for three lengths of the trace and for a trace that never fades
3  how much equal noise in the points shakes the weights, for three lengths of the trace
4  the variance of one point with 1 and with 16 test examples
"""
import numpy as np

from averages_patience import RHO, Y0, drift, reach

NAMES = ("lesson", "erase", "rest")
ONE = np.eye(3)


def push(p, wait, left=.8, slots=200):
    """Erase in slot 0, rest until a lesson in slot `wait`; the loss arrives with the second move of that slot (wait 0: of the erasing)."""
    w, trace, usual = np.zeros(3), np.zeros(3), 0.
    for t in range(slots):
        for move in (0, 1):
            trace = left*trace
            if move == 0 and t <= wait:
                trace = trace+ONE[1 if t == 0 else 0 if t == wait else 2]-p
            m = (-1. if (t, move) == (wait, 1) else 0.)-usual
            w, usual = w+m*trace, usual+.1*m
    return w


def settled(left):
    x = np.linspace(.001, .999, 99_801)
    y = x*Y0/(1-(1-x)*RHO)
    a = drift("G", 1-x, x, 0., y, left**2)
    return float(x[np.argmin(np.abs(a[0]-a[1]))])


def shaking(left, seed=1, slots=400_000, block=2000):
    """Variance per slot of the weights when the chances stay at 1/3 and every point is standard normal noise."""
    rng, trace, usual, moved = np.random.default_rng(seed), np.zeros(3), 0., np.zeros((slots, 3))
    x = ONE[rng.choice(3, slots)]-1/3
    for t, noise in enumerate(rng.standard_normal(slots)):
        trace = left*trace+x[t]
        a, usual = -usual*trace, .9*usual
        trace = left*trace
        moved[t], usual = a+(noise-usual)*trace, usual+.1*(noise-usual)
    return float(moved.reshape(-1, block, 3).sum(1).var(0).mean()/block*(reach(.8)/reach(left))**2)


def spread(b, tests, m=.8):
    """Mean and variance of a point after a lesson from forecast b, over all outcomes."""
    from math import comb
    p, points, weights = (1+m)/2, [], []
    for z, pz in ((1, p), (-1, 1-p)):
        u = (3*b+z)/4
        for k in range(tests+1):
            v = (2*k-tests)/tests
            points.append((u-b)*(2*v-b-u)/3)
            weights.append(pz*comb(tests, k)*p**k*(1-p)**(tests-k))
    mean = np.dot(points, weights)
    return mean, np.dot(weights, (np.array(points)-mean)**2)


if __name__ == "__main__":
    print("1  a loss of 1, per unit of the learning rate, the usual value included")
    for p in ((1/3, 1/3, 1/3), (.5, .25, .25)):
        for wait in range(4):
            print(f"   chances {tuple(round(v, 2) for v in p)}, {'in the slot of the erasing' if wait == 0 else f'with a lesson {wait} slot(s) later'}: ", *(f"{n} {v:+.3f}" for n, v in zip(NAMES, push(np.array(p), wait))))
    print("2  G settles at a share of erasing of", ", ".join(f"{settled(a):.3f} (trace {a})" for a in (.5, .8, .95, .999999)))
    base = shaking(.5)
    print("3  shaking of the weights by equal noise, trace .5 = 1:", ", ".join(f"{shaking(a)/base:.1f} (trace {a})" for a in (.8, .95)), "(400,000 slots, about 6 % sampling error)")
    print("4  a point after one lesson")
    for name, b in (("blank", 0.), ("forecast .6", .6), ("forecast .8", .8), ("forecast .9", .9)):
        (m1, v1), (m16, v16) = spread(b, 1), spread(b, 16)
        print(f"   {name}: mean {m1:+.4f} and {m16:+.4f}, variance with 1 test example {v1:.5f}, with 16 {v16:.5f}, ratio {v16/v1:.2f}")
