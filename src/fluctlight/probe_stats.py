import numpy as np
_TARGET = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float64)

def probe_scores(before, after):
    b = np.asarray(before, dtype=np.float64)
    a = np.asarray(after, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != 4 or b.shape[0] < 1 or b.shape != a.shape:
        raise ValueError("before and after must have shape (n, 4) with n >= 1")
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(a))):
        raise ValueError("before and after must contain only finite values")
    initial = np.mean((b - _TARGET) ** 2, axis=1)
    final = np.mean((a - _TARGET) ** 2, axis=1)
    right = a[:, 0] - a[:, 1]
    left = a[:, 3] - a[:, 2]
    return {
        "initial": initial,
        "final": final,
        "gain": initial - final,
        "right": right,
        "left": left,
        "interaction": 0.5 * (right + left),
        "both": ((right > 0.0) & (left > 0.0)).astype(np.float64),
    }

def intervals(scores):
    if not isinstance(scores, dict) or not scores:
        raise ValueError("scores must be a non-empty dict")
    arrs, n = {}, None
    for k, v in scores.items():
        arr = np.asarray(v, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] < 2 or not np.all(np.isfinite(arr)):
            raise ValueError(f"invalid 1D finite array for key {k!r}")
        if n is None:
            n = arr.shape[0]
        elif arr.shape[0] != n:
            raise ValueError("all score arrays must have the same length")
        arrs[k] = arr
    rng = np.random.default_rng(80817)
    boot = {k: np.empty(10000, dtype=np.float64) for k in arrs}
    for blk in range(40):
        idx = rng.integers(0, n, size=(250, n))
        s, e = blk * 250, (blk + 1) * 250
        for k, arr in arrs.items():
            boot[k][s:e] = arr[idx].mean(axis=1)
    return {
        k: {
            "n": int(n),
            "mean": float(np.mean(arr)),
            "sd": float(np.std(arr, ddof=1)),
            "median": float(np.median(arr)),
            "positive": int(np.sum(arr > 0.0)),
            "tied": int(np.sum(arr == 0.0)),
            "negative": int(np.sum(arr < 0.0)),
            "ci95": np.percentile(boot[k], [2.5, 97.5]).tolist(),
            "ci9875": np.percentile(boot[k], [0.625, 99.375]).tolist(),
        }
        for k, arr in arrs.items()
    }
