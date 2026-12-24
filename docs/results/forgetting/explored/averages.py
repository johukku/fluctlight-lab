"""Averages only: the drift of the three weights of experiment 25B from the derived formulas (docs/experiments/phase1-forgetting-execution.md, 1.2).

No individuals and no random numbers. Written before any life of experiment 25 was simulated.
"""
import sys

import numpy as np

RHO, E0, EINF = 9/16, .64, .36/7
Y0 = E0-EINF
RATE = 1.5*.8*(1-.1*.8/(1-.72))          # per unit of beta


def drift(kind, p, x, r, Y):
    kappa = p*RHO+r
    S = .64/(1-.64*kappa)
    if kind == "G":
        return np.array([7/48*(p*(1-p)*Y-p*p*(1-RHO)*Y*S), 7/48*x*p*(-Y+(Y0-Y)*S), -7/48*r*p*Y])
    if kind == "D":
        SD = S*.36/(.36+.64*p)
        return np.array([p*p*9/48*SD*(1-RHO)*Y, -x*p*9/48*SD*(Y0-Y), 0.])
    if kind == "I":
        f = 1-S*(7*p+16*x)/16
        return np.array([p*7/48*Y*f, -x*16/48*(Y0-Y)*f, 0.])
    return np.zeros(3)


def run(kind, beta=.5, T=192, start=None):
    w, e = np.zeros(3), EINF+Y0*RHO**8
    ps, es = [], []
    for t in range(T):
        q = np.exp(w-w.max())
        q /= q.sum()
        ps.append(q)
        p, x, r = q
        w = w+beta*RATE*drift(kind, p, x, r, e-EINF)
        e = p*(RHO*e+.0225)+x*E0+r*e
        es.append(e)
    return np.array(ps), np.array(es)


for T in (2,) if "--dry-run" in sys.argv else (192, 1536):
    for k in ("0", "G", "D", "I"):
        p, e = run(k, T=T)
        print(T, k, "p(97-192 or last half)", p[T//2:].mean(0).round(3), "E", e.mean().round(4), "end", p[-1].round(3), e[-1].round(3))
