from collections.abc import Mapping
import math
import numpy as np

_KEYS = ("W-V", "W-G")
_V = np.array([1.5, 2.5, -3.0, 0.0, 0.0, 0.0], dtype=np.float64)
_V_NORM_SQ = float(_V @ _V)
_CANDIDATE_K = (1, 2, 4, 8)
_BOOT_SEED = 90917
_BOOT_RESAMPLES = 20000
_BOOT_CHUNK = 200


def _validate_diffs(diffs, *, fixed_k=None):
    if not isinstance(diffs, Mapping) or set(diffs.keys()) != set(_KEYS):
        raise ValueError(f"diffs must be a mapping with exact keys {_KEYS}")
    arrays = {}
    for key in _KEYS:
        arr = np.asarray(diffs[key], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
            raise ValueError(f"{key} must be a 2D array with N>=2 and K>=1")
        if fixed_k is not None and arr.shape[1] != fixed_k:
            raise ValueError(f"{key} must have shape (N, {fixed_k})")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{key} must contain only finite values")
        arrays[key] = arr
    if arrays["W-V"].shape != arrays["W-G"].shape:
        raise ValueError("W-V and W-G arrays must have the same shape")
    return arrays


def project_weights(w):
    arr = np.asarray(w)
    if arr.dtype != np.float32:
        raise ValueError("w must have dtype float32")
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError("w must have shape (N, 6)")
    if not np.all(np.isfinite(arr)):
        raise ValueError("w must contain only finite values")
    g = np.clip((arr.astype(np.float64) @ _V) / _V_NORM_SQ, 0.0, 4.0 / 3.0)
    proj = (g[:, None] * _V).astype(np.float32)
    return g, proj


def precision(diffs):
    arrays = _validate_diffs(diffs, fixed_k=8)
    details = {}
    for key in _KEYS:
        arr = arrays[key]
        within = float(np.mean(np.var(arr, axis=1, ddof=1)))
        row_means = np.mean(arr, axis=1)
        between = float(max(0.0, float(np.var(row_means, ddof=1)) - within / 8.0))
        halfwidths = {
            str(k): float(2.24 * math.sqrt((between + within / k) / 1024.0))
            for k in _CANDIDATE_K
        }
        details[key] = {
            "within": within,
            "between": between,
            "halfwidths": halfwidths,
        }

    chosen_k = 8
    adequate = False
    for k in _CANDIDATE_K:
        if all(details[key]["halfwidths"][str(k)] <= 1.0 for key in _KEYS):
            chosen_k = k
            adequate = True
            break

    return {"k": int(chosen_k), "adequate": bool(adequate), "details": details}


def compare(diffs):
    arrays = _validate_diffs(diffs)
    means = {key: np.mean(arrays[key], axis=1) for key in _KEYS}
    n = arrays["W-V"].shape[0]

    rng = np.random.default_rng(_BOOT_SEED)
    boot = {key: np.empty(_BOOT_RESAMPLES, dtype=np.float64) for key in _KEYS}
    for start in range(0, _BOOT_RESAMPLES, _BOOT_CHUNK):
        idx = rng.integers(0, n, size=(_BOOT_CHUNK, n))
        for key in _KEYS:
            boot[key][start : start + _BOOT_CHUNK] = means[key][idx].mean(axis=1)

    result = {}
    for key in _KEYS:
        x = means[key]
        low, high = np.percentile(boot[key], [1.25, 98.75], method="linear")
        result[key] = {
            "mean": float(np.mean(x)),
            "sd": float(np.std(x, ddof=1)),
            "median": float(np.median(x)),
            "positive": int(np.sum(x > 0.0)),
            "tied": int(np.sum(x == 0.0)),
            "negative": int(np.sum(x < 0.0)),
            "ci": [float(low), float(high)],
        }
    return result
