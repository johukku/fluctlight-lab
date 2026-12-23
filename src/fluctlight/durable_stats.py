"""Scores and intervals for experiment 20 and its extensions. float64 NumPy; imports no model code."""
from statistics import NormalDist

import numpy as np

LIMITS = (0., .005, .005, .005, .005, .005)
S, I, E, L = range(4)


def z_value(tests):
    return NormalDist().inv_cdf(1-.05/(2*tests))


def value(y, choice):
    """y: [unit, world, (on, off)]; choice: 1 = on, [unit] or [unit, world]."""
    c = np.asarray(choice)
    c = np.broadcast_to(c[:, None] if c.ndim == 1 else c, y.shape[:2])
    return np.where(c == 1, y[..., 0], y[..., 1])


def six(y, short, long):
    """The six planned columns, one row per unit."""
    a, b = value(y, short), value(y, 1-np.asarray(short))
    f = value(y, long)
    common = y[:, [E, L]].mean(1).max(-1)                 # best single setting for both, seen afterwards
    return np.stack([a[:, S]-b[:, S], b[:, I]-a[:, I], b[:, E]-a[:, E], a[:, L]-b[:, L],
                     (f-a).mean(1), f[:, [E, L]].mean(1)-common], 1)


def describe(x, z, limit=None):
    x = np.asarray(x, float)
    n, mean, sd = len(x), float(x.mean()), float(x.std(ddof=1))
    half = z*sd/np.sqrt(n)
    out = dict(mean=mean, sd=sd, median=float(np.median(x)), lower=mean-half, upper=mean+half, n=n,
               positive=int((x > 0).sum()), zero=int((x == 0).sum()), negative=int((x < 0).sum()))
    if limit is not None:
        out.update(limit=limit, verdict=verdict(out, limit) if sd > 0 else "hold")
    return out


def verdict(r, limit):
    return "support" if r["lower"] > limit else "reject" if r["upper"] < limit else "hold"


def resample(x, tests, reps=20_000, seed=20):
    """Units drawn with replacement, all columns together."""
    rng, n = np.random.default_rng(seed), len(x)
    means = np.empty((reps, x.shape[1]))
    for i in range(0, reps, 500):
        weight = rng.multinomial(n, np.full(n, 1/n), size=min(500, reps-i))
        means[i:i+500] = weight@x/n
    tail = .05/(2*tests)
    return np.quantile(means, [tail, 1-tail], axis=0)


def units(x, block=1024, low=8192, high=32768):
    """Confirmation size from the development spread of the six columns."""
    s = float(x.std(0, ddof=1).max())
    raw = (1.2*z_value(6)*s/.0025)**2
    return dict(largest_sd=s, raw=raw, units=int(np.clip(np.ceil(raw/block)*block, low, high)), capped=bool(raw > high))


def ratio(top, bottom, z):
    """Ratio of means over units, linearised."""
    r = top.mean()/bottom.mean()
    half = z*float(((top-r*bottom)/bottom.mean()).std(ddof=1))/np.sqrt(len(top))
    return dict(value=float(r), lower=float(r-half), upper=float(r+half), n=len(top))


def fade_columns(y, short, own):
    """20B. y: [unit, rate, world, (on, off)] for the lasting (0) and the fading (1) learner; own: [unit, rate, world]."""
    c = np.asarray(short)[:, None, None]
    a = np.where(c == 1, y[..., 0], y[..., 1])
    b = np.where(c == 1, y[..., 1], y[..., 0])
    f = np.where(np.asarray(own) == 1, y[..., 0], y[..., 1])
    across_worlds = y[:, 1].mean(1).max(-1)
    across_selves = y[:, :, 0].mean(1).max(-1)
    return np.stack([a[:, 1, 0]-b[:, 1, 0], b[:, 0, 0]-a[:, 0, 0], b[:, 1, 1]-a[:, 1, 1],
                     f[:, 1].mean(1)-across_worlds, f[:, :, 0].mean(1)-across_selves], 1)


def fit(gain, delta, theory, z, width=.15):
    """20B, B6. gain: food of the short choice minus its opposite, [unit, rate, world]."""
    rows, one_room = [], .125*np.abs(delta)
    for i in range(gain.shape[1]):
        for w in range(gain.shape[2]):
            r = ratio(gain[:, i, w], one_room, z)
            t = float(theory[i, w])
            rows.append(dict(r, rate=i, world="PQ"[w], theory=t,
                             inside=bool(t-width < r["lower"] and r["upper"] < t+width)))
    return rows
