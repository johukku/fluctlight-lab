"""Design and paired inference for paid observations."""
import math

import numpy as np

from fluctlight.nutrient_stats import DRAWS, require, sign, stats

PRIMARY = ("use_pt", "look_pt")
BOOT_SEED = 140918
BASES = {"dry": 30_000_000, "pilot": 31_000_000, "confirm": 32_000_000}


def inputs(stage, n, *, bases=BASES):
    seeds = np.arange(n) + bases[stage]
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        bits = 2*rng.integers(0, 2, 65).astype(np.int32) - 1
        rows.append((bits[:32], bits[32], bits[33:], rng.logistic(size=(32, 2)).astype(np.float32)))
    target, code, random, noise = map(np.stack, zip(*rows))
    if stage == "dry":
        target, random, noise = target[:, :1], random[:, :1], noise[:, :1]
        noise[:, 0, 0] = -1.
    return dict(seed=seeds, target=target, code=code, random=random,
                signal=target*code[:, None], noise=noise)


def design(sds, *, target=1.):
    require(len(sds) == 2 and np.isfinite(sds).all() and min(sds) >= 0, "invalid SD")
    raw = 128*math.ceil((2.25*max(sds)/target)**2/128)
    n = min(4096, max(512, raw))
    half = [float(2.25*s/math.sqrt(n)) for s in sds]
    return dict(sds=list(map(float, sds)), raw_n=raw, n=n, halfwidths_pt=half,
                precision_shortfall=max(half) > target)


def probe(weights, code):
    """Accuracy in a fresh, balanced room under the cue mapping, conditional on seeing."""
    _, bias, slope = weights.astype(float).T
    z = slope * code
    return .5/(1+np.exp(-bias-z)) + .5/(1+np.exp(bias-z))


def paired_looks(left, right):
    require(left.shape == right.shape and left.shape[1] == 32, "room count")
    common = (left >= 0) & (right >= 0)
    return common, np.where(common, left-right, 0)


def compare(cols, *, keys=PRIMARY, seed=BOOT_SEED):
    x = np.column_stack([cols[k] for k in keys]).astype(float)
    n = len(x)
    rng = np.random.default_rng(seed)
    b = np.empty((DRAWS, 2))
    for i in range(0, DRAWS, 100):
        b[i:i+100] = x[rng.integers(0, n, size=(100, n))].mean(1)
    result = {}
    for j, key in enumerate(keys):
        s = stats(x[:, j])
        ci = np.percentile(b[:, j], [1.25, 98.75], method="linear").tolist()
        width = 2.2414*s["sd"]/math.sqrt(n)
        normal = [s["mean"]-width, s["mean"]+width]
        stable = sign(ci) == sign(normal) and np.ptp(x[:, j]) > 0
        result[key] = dict(**s, ci=ci, normal=normal, direction_met=s["mean"] > 0,
                           verdict=sign(ci) if stable else "inconclusive")
    return result
