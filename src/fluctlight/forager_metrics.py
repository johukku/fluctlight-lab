import numpy as np


def per_world(res):
    action = np.asarray(res["action"])
    alive = np.asarray(res["alive"], dtype=bool)
    seen_here = np.asarray(res["seen_here"], dtype=bool)
    eaten = np.asarray(res["eaten"], dtype=np.float64)
    if action.ndim != 2 or action.shape[1] == 0:
        raise ValueError("arrays must be 2D [world, time] with time > 0")
    if not (alive.shape == action.shape == seen_here.shape == eaten.shape):
        raise ValueError("input array shapes must match")
    w = action.shape[0]
    alive_before = np.concatenate([np.ones((w, 1), dtype=bool), alive[:, :-1]], axis=1)
    if np.any(alive & ~alive_before):
        raise ValueError("alive cannot recover from False to True")
    if not np.array_equal(action != -1, alive_before):
        raise ValueError("action == -1 must match post-death steps")
    if np.any(alive_before & ((action < 0) | (action > 4))):
        raise ValueError("active action must be in 0..4")
    intake = np.where(alive_before, eaten, 0.0).sum(axis=1)
    empty = alive_before & ~seen_here
    empty_steps = empty.sum(axis=1).astype(np.int64)
    misses = (empty & (action == 4)).sum(axis=1).astype(np.int64)
    miss_rate = np.full(w, np.nan, dtype=np.float64)
    nz = empty_steps > 0
    miss_rate[nz] = misses[nz] / empty_steps[nz]
    return {
        "intake": intake, "empty_steps": empty_steps, "misses": misses,
        "miss_rate": miss_rate, "ever_ate": (intake > 0).astype(np.int64),
        "survived": alive[:, -1].astype(np.int64),
    }


def paired_stats(x):
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("x must be 1D")
    vals = arr[~np.isnan(arr)]
    n = int(vals.size)
    pos, tied, neg = int(np.sum(vals > 0)), int(np.sum(vals == 0)), int(np.sum(vals < 0))
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "median": None, "positive": 0, "tied": 0, "negative": 0, "ci95": None}
    mean, median = float(np.mean(vals)), float(np.median(vals))
    if n == 1:
        return {"n": 1, "mean": mean, "sd": None, "median": median, "positive": pos, "tied": tied, "negative": neg, "ci95": None}
    rng = np.random.default_rng(671203)
    boot = vals[rng.integers(0, n, size=(10000, n))].mean(axis=1)
    ci95 = [float(v) for v in np.quantile(boot, [0.025, 0.975])]
    return {"n": n, "mean": mean, "sd": float(np.std(vals, ddof=1)), "median": median, "positive": pos, "tied": tied, "negative": neg, "ci95": ci95}
