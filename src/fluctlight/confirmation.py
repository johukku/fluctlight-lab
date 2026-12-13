import numpy as np
from scipy import stats

_KEYS = ("A", "B", "C", "D")
_PAIRS = (("C-A", "C", "A"), ("C-B", "C", "B"), ("C-D", "C", "D"), ("B-A", "B", "A"), ("D-A", "D", "A"))


def compare_intake(intake):
    if not isinstance(intake, dict) or set(intake) != set(_KEYS):
        raise ValueError("intake must be a dict with keys A, B, C, D")
    arr = {}
    n = None
    for k in _KEYS:
        a = np.asarray(intake[k], dtype=np.float64)
        if a.ndim != 1 or a.size < 2 or not np.all(np.isfinite(a)):
            raise ValueError(f"invalid 1D finite array for key {k}")
        if n is None:
            n = a.size
        elif a.size != n:
            raise ValueError("array length mismatch")
        arr[k] = a
    diffs = {name: arr[x] - arr[y] for name, x, y in _PAIRS}
    rng = np.random.default_rng(71137)
    boot = {name: np.empty(20000, dtype=np.float64) for name, _, _ in _PAIRS}
    for i in range(40):
        idx = rng.integers(0, n, size=(500, n))
        sl = slice(i * 500, (i + 1) * 500)
        for name, d in diffs.items():
            boot[name][sl] = d[idx].mean(axis=1)
    out = {}
    for name, _, _ in _PAIRS:
        d = diffs[name]
        mean = float(np.mean(d))
        sd = float(np.std(d, ddof=1))
        p_t = None if sd == 0.0 else float(2.0 * stats.t.sf(abs(mean) / (sd / np.sqrt(n)), df=n - 1))
        q95 = np.quantile(boot[name], [0.025, 0.975], method="linear")
        qf = None if name == "C-A" else np.quantile(boot[name], [0.00625, 0.99375], method="linear")
        out[name] = {
            "n": int(n), "mean": mean, "sd": sd, "median": float(np.median(d)),
            "positive": int(np.sum(d > 0)), "tied": int(np.sum(d == 0)), "negative": int(np.sum(d < 0)),
            "ci95": (float(q95[0]), float(q95[1])),
            "ci_family": None if qf is None else (float(qf[0]), float(qf[1])),
            "p_t": p_t,
        }
    return out
