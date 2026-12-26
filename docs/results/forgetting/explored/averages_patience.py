"""Averages only, for any length of the trace: what experiment 25G should show if the formulas of 1.2 hold (docs/experiments/phase1-forgetting-execution.md, 14.4).

No individuals and no random numbers. Written before any life of 25G was simulated. left: share of the trace that is left after one move; a slot is two moves.
The learning speed is adjusted so that a point reaches the answer of its own slot equally strongly for every length.
"""
import sys

import numpy as np

RHO, E0, EINF = 9/16, .64, .36/7
Y0 = E0-EINF


def reach(left):
    """How strongly a point changes the weight of its own slot's answer, the usual value included; per unit of the learning rate."""
    return left*(1-.1*left/(1-.9*left))


def drift(way, p, x, r, y, d):
    """d: share of the trace left after one slot. The table of 1.2 is d = 0.64."""
    s = d/(1-d*(p*RHO+r))
    if way == "G":
        return 7/48*np.array([p*(1-p)*y-p*p*(1-RHO)*y*s, x*p*(-y+(Y0-y)*s), -r*p*y])
    if way == "D":
        s *= (1-d)/(1-d+d*p)
        return 9/48*np.array([p*p*s*(1-RHO)*y, -x*p*s*(Y0-y), 0])
    f = 1-s*(7*p+16*x)/16
    return np.array([7/48*p*y*f, -16/48*x*(Y0-y)*f, 0])


def life(way, left, slots, beta=.5):
    w, y, chances, errors = np.zeros(3), 0., [], []
    for _ in range(slots):
        q = np.exp(w-w.max())
        q /= q.sum()
        w = w+1.5*reach(.8)*beta*drift(way, *q, y, left**2)
        y = q[0]*RHO*y+q[1]*Y0+q[2]*y
        chances.append(q)
        errors.append(y+EINF)
    return np.mean(chances[slots//2:], 0), np.mean(errors), np.mean(errors[slots//2:])


if __name__ == "__main__":
    for slots in (4,) if "--dry-run" in sys.argv else (192, 1536):
        for left in (.5, .8, .9, .95, .98):
            print(f"{slots} slots, left {left}, learning rate x {reach(.8)/reach(left):.3f}: "
                  + " | ".join("{}: lesson {:.3f} erase {:.3f} rest {:.3f} error {:.3f} second half {:.3f}".format(w, *q, a, b) for w in "GDI" for q, a, b in [life(w, left, slots)]))
