"""Paired data design and inference for the two-label transfer experiment."""
from __future__ import annotations

import math

import numpy as np

BASES = {"dry": (21_000_000, 22_000_000), "pilot": (23_000_000, 24_000_000),
         "confirm": (25_000_000, 26_000_000)}
ARMS = ("F", "S", "D")
PRIMARY = ("D_match", "D_minus_S_match")
BOOT_SEED = 120917
DRAWS = 20_000


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inputs(stage, n, steps):
    out = {}
    for key, base in zip(("train", "eval"), BASES[stage], strict=True):
        seeds = np.arange(base, base+n)
        labels = np.empty((n, 16, 16), np.int32)
        noises = np.empty((n, steps, 5), np.float32)
        for i, seed in enumerate(seeds):
            rng = np.random.default_rng(seed)
            u = rng.random((16, 16))
            labels[i] = np.where(u < .2, 1, np.where(u < .4, 2, 0))
            labels[i, 8, 8] = 0
            noises[i] = rng.gumbel(size=(steps, 5))
        out.update({key+"_seed": seeds, key+"_labels": labels, key+"_noise": noises})
    return out


def unique(*batches):
    for suffix in ("seed", "labels", "noise"):
        data = np.concatenate([b[p+"_"+suffix] for b in batches for p in ("train", "eval")])
        require(np.isfinite(data).all(), "nonfinite "+suffix)
        require(len({v.tobytes() for v in data}) == len(data), "duplicate "+suffix)


def design(sds):
    v = np.asarray(sds, dtype=float)
    require(v.shape == (2,) and np.isfinite(v).all() and v.min() >= 0, "bad pilot SD")
    raw = 64 * math.ceil((2.25 * v.max() / .5)**2 / 64)
    n = min(2048, max(256, raw))
    half = 2.25 * v / math.sqrt(n)
    return dict(sds=v.tolist(), raw_n=raw, n=n, halfwidths=half.tolist(),
                precision_shortfall=bool(half.max() > .5))


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    require(x.ndim == 1 and len(x) >= 2 and np.isfinite(x).all(), "invalid series")
    return dict(n=len(x), mean=float(x.mean()), sd=float(x.std(ddof=1)),
                median=float(np.median(x)), positive=int((x>0).sum()),
                tied=int((x==0).sum()), negative=int((x<0).sum()))


def match(aa, ab, ba, bb):
    x = np.asarray([aa, ab, ba, bb], dtype=np.float64)
    require(x.ndim == 2 and np.isfinite(x).all(), "invalid transfer cells")
    return ((x[0] - x[1]) + (x[3] - x[2])) / 2


def convolution(x):
    """Quantiles of the empirical bootstrap law, on a lattice of spacing 1.5/n."""
    n = len(x)
    require(np.all(x % 1.5 == 0), "non-lattice difference")
    k = (x / 1.5).astype(int)
    offset = int(k.min())
    freq = np.bincount(k - offset) / n
    size = 1 << int(n * (len(freq)-1)).bit_length()
    p = np.fft.irfft(np.fft.rfft(freq, size) ** n, size)
    require(p.min() > -1e-10 and abs(p.sum()-1) < 1e-9, "invalid convolution")
    cdf = np.maximum(p, 0).cumsum()
    return ((np.searchsorted(cdf / cdf[-1], [.0125, .9875]) + n*offset)*1.5/n).tolist()


def sign(ci):
    return "positive" if ci[0] > 0 else ("negative" if ci[1] < 0 else "inconclusive")


def compare(first, second, *, keys=PRIMARY, seed=BOOT_SEED):
    data = np.stack([first, second], axis=1).astype(float)
    n = len(data)
    require(data.shape == (n, 2) and n >= 2 and np.isfinite(data).all(), "bad contrasts")
    rng = np.random.default_rng(seed)
    boot = np.empty((DRAWS, 2))
    for i in range(0, DRAWS, 100):
        idx = rng.integers(0, n, (min(100, DRAWS-i), n))
        boot[i:i+len(idx)] = data[idx].mean(axis=1)
    out = {}
    for j, key in enumerate(keys):
        x = data[:, j]
        ci = np.percentile(boot[:, j], [1.25, 98.75], method="linear").tolist()
        exact = convolution(x)
        degenerate = bool(np.ptp(x) == 0)
        verdict = sign(ci) if not degenerate and sign(ci) == sign(exact) else "inconclusive"
        out[key] = dict(**stats(x), ci=ci, convolution=exact, degenerate=degenerate,
                        direction_met=bool(x.mean()>0), verdict=verdict)
    return out
