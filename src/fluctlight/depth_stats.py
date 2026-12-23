"""Scores and intervals for 19B and 19C. float64 NumPy; imports no model code."""
from statistics import NormalDist

import numpy as np

SOURCES = ("own", "noself", "borrowed")
RULES = ("self", "none", "stale", "other")


def softmax(w):
    w = np.asarray(w, float)
    e = np.exp(w-w.max(-1, keepdims=True))
    return e/e.sum(-1, keepdims=True)


def contrast(v, cue):
    """[v(rich) - v(poor)]/2. cue lists the rich, the poor and the middle gate."""
    return (np.take_along_axis(v, cue[..., :1], -1)-np.take_along_axis(v, cue[..., 1:2], -1))[..., 0]/2


def first_order(p, d):
    return p*(d-(p*d).sum(-1, keepdims=True))


def score(r, cue):
    """r: arrays shaped [couple, member, ...] at one age. Returns true change and loss per rule."""
    p = softmax(r["off"])
    d = np.asarray(r["d"], float)
    noself = d + .75*np.asarray(r["point"], float)[..., None]*np.asarray(r["share"], float)
    updates = dict(own=d, noself=noself-noself.mean(-1, keepdims=True), borrowed=d[:, ::-1])
    selves = dict(self=p, none=np.full(p.shape, 1/3), stale=np.asarray(r["stale"], float), other=p[:, ::-1])
    size, loss = {}, {}
    for s, u in updates.items():
        true = contrast(softmax(r["off"]+u)-p, cue)
        size[s] = np.abs(true)
        for k, q in selves.items():
            # Comparing the raw updates, not q=1/3 products, keeps exact ties exact.
            guess = contrast(u, cue) if k == "none" else contrast(first_order(q, u), cue)
            loss[s, k] = np.abs(true)*(1-np.sign(guess)*np.sign(true))
    return size, loss


class Ratio:
    """A ratio of sums over independent units, with its linearised unit terms."""
    def __init__(self, top, bottom):
        self.value = top.sum()/bottom.sum()
        self.terms = (top-self.value*bottom)/bottom.mean()

    def __sub__(self, other):
        out = object.__new__(Ratio)
        out.value, out.terms = self.value-other.value, self.terms-other.terms
        return out

    def report(self, tail):
        n = len(self.terms)
        se = float(self.terms.std(ddof=1)/np.sqrt(n))
        z = NormalDist().inv_cdf(1-tail)
        return dict(value=float(self.value), se=se, lower=float(self.value-z*se), upper=float(self.value+z*se),
                    n=n, tail=tail)


def middle_outside(d, cue):
    """True where the gate left out of the comparison has the largest or smallest update."""
    a, b, m = np.moveaxis(np.take_along_axis(np.asarray(d, float), cue, -1), -1, 0)
    return (m > np.maximum(a, b)) | (m < np.minimum(a, b))


def shares(size, loss, good):
    return {(s, k): Ratio(loss[s, k][good].sum(1), size[s][good].sum(1)) for s in SOURCES for k in RULES}


def verdict(r, limit):
    return "support" if r["lower"] > limit else "reject" if r["upper"] < limit else "hold"


def judge_owner(s):
    tail = .05/4
    pairs = dict(B1=(s["noself", "none"]-s["own", "none"], .02), B2=(s["borrowed", "none"]-s["own", "none"], .02),
                 B3=(s["own", "none"]-s["own", "self"], .02), B4=(s["own", "other"]-s["own", "none"], .05))
    out = {}
    for k, (r, limit) in pairs.items():
        r = r.report(tail)
        out[k] = dict(r, limit=limit, verdict=verdict(r, limit))
    return out


def lasting(d, after):
    """Share of the first weight difference left, per room, projected on that difference."""
    return [Ratio((after[:, h]*d).sum(1), (d*d).sum(1)) for h in range(after.shape[1])]


def inside(r, low, high):
    return "support" if low < r["lower"] and r["upper"] < high else "miss"


def judge_lasting(d, out, theory):
    """out[world]: weights [state, room, 3], rich and need [state, room]."""
    left, deaf = lasting(d, out["flat"]["weights"])[8].report(.025), lasting(d, out["deaf"]["weights"])[8].report(.025)
    first = out["hold"]["rich"][:, 0]
    total = Ratio(np.sign(first)*out["hold"]["rich"].sum(1), np.abs(first)).report(.025)
    swap = Ratio(np.sign(first)*out["swap"]["rich"][:, :16].sum(1), np.abs(first)).report(.025)
    return dict(C1=dict(left, theory=theory, verdict=inside(left, .686, .746)),
                C2=dict(deaf, theory=1., verdict=inside(deaf, .97, 1.03)),
                C4=dict(total, limit=20, verdict="support" if total["lower"] > 20 else "miss"),
                C5=dict(swap, limit=0, verdict="support" if swap["upper"] < 0 else "miss"))
