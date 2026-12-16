"""Statistical analysis, sample-size sizing, and input checks for experiment 10."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import math
import numpy as np

from fluctlight.forager_metrics import per_world

DIFF_KEYS = ("D-S", "D-H")
BOOT_SEED = 100917
BOOT_RESAMPLES = 20000
BOOT_CHUNK = 200
CONFIRM_MIN_N = 256
CONFIRM_MAX_N = 2048
CONFIRM_STEP_N = 64
HALFWIDTH_Z = 2.24

SEED_BASES = {
    "pilot": (12_000_000, 13_000_000),
    "confirm": (14_000_000, 15_000_000),
    "dry": (16_000_000, 17_000_000),
}


def make_seed_pairs(stage: str, n_pairs: int) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint 0-indexed (train_seeds, eval_seeds) for the given stage."""
    if stage not in SEED_BASES:
        raise ValueError(f"Unknown stage: {stage!r}. Expected one of {tuple(SEED_BASES)}.")
    if not isinstance(n_pairs, (int, np.integer)) or int(n_pairs) < 1:
        raise ValueError("n_pairs must be a positive integer")
    n = int(n_pairs)
    train_base, eval_base = SEED_BASES[stage]
    idx = np.arange(n, dtype=np.int64)
    train_seeds = train_base + idx
    eval_seeds = eval_base + idx
    all_seeds = np.concatenate([train_seeds, eval_seeds])
    if np.unique(all_seeds).size != 2 * n:
        raise ValueError("Duplicate or overlapping train/eval seeds")
    return train_seeds, eval_seeds


def check_unique_inputs(
    train_seeds: np.ndarray,
    eval_seeds: np.ndarray,
    train_foods: np.ndarray,
    train_noises: np.ndarray,
    eval_foods: np.ndarray,
    eval_noises: np.ndarray,
) -> dict:
    """Verify seed uniqueness, finite inputs, valid map structure, and no duplicate maps/noises."""
    ts = np.asarray(train_seeds, dtype=np.int64)
    es = np.asarray(eval_seeds, dtype=np.int64)
    tf = np.asarray(train_foods)
    tn = np.asarray(train_noises)
    ef = np.asarray(eval_foods)
    en = np.asarray(eval_noises)

    if ts.ndim != 1 or es.ndim != 1 or ts.shape != es.shape or ts.size < 1:
        raise ValueError("train_seeds and eval_seeds must be non-empty 1D arrays of equal length")
    n = int(ts.size)
    if tf.shape != (n, 16, 16) or ef.shape != (n, 16, 16):
        raise ValueError("Expected train_foods and eval_foods of shape (N, 16, 16)")
    if tn.ndim != 3 or en.ndim != 3 or tn.shape != en.shape or tn.shape[0] != n or tn.shape[2] != 5:
        raise ValueError("Expected train_noises and eval_noises of shape (N, T, 5)")
    if not (
        np.isfinite(tf).all()
        and np.isfinite(ef).all()
        and np.isfinite(tn).all()
        and np.isfinite(en).all()
    ):
        raise ValueError("Non-finite values in generated worlds")
    if np.any(tf[:, 8, 8] != 0.0) or np.any(ef[:, 8, 8] != 0.0):
        raise ValueError("Start cell (8, 8) must be empty on all maps")

    all_seeds = np.concatenate([ts, es])
    unique_seeds = int(np.unique(all_seeds).size)
    if unique_seeds != 2 * n:
        raise ValueError(f"Duplicate seeds detected: {unique_seeds} unique out of {2 * n}")

    map_hashes = {
        hashlib.blake2b(np.ascontiguousarray(arr).tobytes(), digest_size=16).digest()
        for arr in np.concatenate([tf, ef], axis=0)
    }
    noise_hashes = {
        hashlib.blake2b(np.ascontiguousarray(arr).tobytes(), digest_size=16).digest()
        for arr in np.concatenate([tn, en], axis=0)
    }
    if len(map_hashes) != 2 * n:
        raise ValueError(f"Duplicate food maps detected: {len(map_hashes)} unique out of {2 * n}")
    if len(noise_hashes) != 2 * n:
        raise ValueError(f"Duplicate noise arrays detected: {len(noise_hashes)} unique out of {2 * n}")

    return {
        "passed": True,
        "n_pairs": n,
        "unique_seeds": unique_seeds,
        "unique_maps": len(map_hashes),
        "unique_noises": len(noise_hashes),
    }


def choose_confirm_n(sd_ds: float, sd_dh: float) -> dict:
    """Compute confirm pair count 64*ceil((2.24*s)^2/64) clamped to [256, 2048]."""
    s1 = float(sd_ds)
    s2 = float(sd_dh)
    if not (math.isfinite(s1) and math.isfinite(s2)) or s1 < 0.0 or s2 < 0.0:
        raise ValueError("SD values must be finite and non-negative")
    max_sd = max(s1, s2)
    raw_n = CONFIRM_STEP_N * math.ceil(((HALFWIDTH_Z * max_sd) ** 2) / float(CONFIRM_STEP_N))
    confirm_n = max(CONFIRM_MIN_N, min(CONFIRM_MAX_N, int(raw_n)))
    halfwidth = HALFWIDTH_Z * max_sd / math.sqrt(confirm_n)
    return {
        "sd_D-S": s1,
        "sd_D-H": s2,
        "max_sd": float(max_sd),
        "raw_n": int(raw_n),
        "confirm_n": int(confirm_n),
        "predicted_halfwidth": float(halfwidth),
        "adequate": bool(halfwidth <= 1.0),
    }


def _validate_diffs(diffs: Mapping) -> dict[str, np.ndarray]:
    if not isinstance(diffs, Mapping) or set(diffs.keys()) != set(DIFF_KEYS):
        raise ValueError(f"diffs must be a mapping with exact keys {DIFF_KEYS}")
    arrays = {}
    for key in DIFF_KEYS:
        arr = np.asarray(diffs[key], dtype=np.float64)
        if arr.ndim != 1 or arr.size < 2:
            raise ValueError(f"{key} must be a 1D array with N>=2")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{key} must contain only finite values")
        arrays[key] = arr
    if arrays["D-S"].shape != arrays["D-H"].shape:
        raise ValueError("D-S and D-H arrays must have the same length")
    return arrays


def compare(diffs: Mapping) -> dict[str, dict]:
    """Paired summary and simultaneous two-difference percentile bootstrap (97.5%, seed 100917)."""
    arrays = _validate_diffs(diffs)
    n = int(arrays["D-S"].size)

    rng = np.random.default_rng(BOOT_SEED)
    boot = {key: np.empty(BOOT_RESAMPLES, dtype=np.float64) for key in DIFF_KEYS}
    for start in range(0, BOOT_RESAMPLES, BOOT_CHUNK):
        idx = rng.integers(0, n, size=(BOOT_CHUNK, n))
        for key in DIFF_KEYS:
            boot[key][start : start + BOOT_CHUNK] = arrays[key][idx].mean(axis=1)

    result = {}
    for key in DIFF_KEYS:
        x = arrays[key]
        low, high = np.percentile(boot[key], [1.25, 98.75], method="linear")
        result[key] = {
            "n": n,
            "mean": float(np.mean(x)),
            "sd": float(np.std(x, ddof=1)),
            "median": float(np.median(x)),
            "positive": int(np.sum(x > 0.0)),
            "tied": int(np.sum(x == 0.0)),
            "negative": int(np.sum(x < 0.0)),
            "ci": [float(low), float(high)],
        }
    return result


def both_contexts(res: Mapping, *, steps: int | None = None) -> np.ndarray:
    """Return bool[N] indicating worlds that experienced both empty and occupied live steps."""
    action = np.asarray(res["action"])
    seen_here = np.asarray(res["seen_here"], dtype=bool)
    if action.ndim != 2 or seen_here.shape != action.shape:
        raise ValueError("action and seen_here must be matching 2D arrays")
    if steps is not None:
        if steps < 1 or steps > action.shape[1]:
            raise ValueError("steps out of range")
        action = action[:, :steps]
        seen_here = seen_here[:, :steps]
    live = action >= 0
    has_empty = np.any(live & ~seen_here, axis=1)
    has_occupied = np.any(live & seen_here, axis=1)
    return has_empty & has_occupied


def summarize_vector(values: np.ndarray) -> dict:
    """Return mean, sample SD, and median for a finite 1D vector."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 1 or not np.all(np.isfinite(arr)):
        raise ValueError("Expected non-empty finite 1D array")
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "mean": float(np.mean(arr)),
        "sd": sd,
        "median": float(np.median(arr)),
    }


def summarize_rollout(res: Mapping, *, snapshot_steps: int | None = None) -> tuple[dict, dict]:
    """Compute per-world metrics and aggregate secondary summaries for a rollout batch."""
    pw = per_world(res)
    n = int(pw["intake"].size)
    died = (1 - pw["survived"]).astype(np.int64)
    never_ate = (1 - pw["ever_ate"]).astype(np.int64)
    clipped_total = np.asarray(res["clipped"], dtype=np.int64).sum(axis=1)
    both_all = both_contexts(res).astype(np.int64)
    cumulative = np.cumsum(np.asarray(res["eaten"], dtype=np.float64), axis=1)
    valid_miss = pw["miss_rate"][~np.isnan(pw["miss_rate"])]

    per_pair = {
        **pw,
        "died": died,
        "never_ate": never_ate,
        "clipped_total": clipped_total,
        "both_contexts": both_all,
    }
    summary = {
        "n": n,
        "mean": float(np.mean(pw["intake"])),
        "sd": float(np.std(pw["intake"], ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(pw["intake"])),
        "survivors": int(pw["survived"].sum()),
        "died": int(died.sum()),
        "death_rate": float(np.mean(died)),
        "ever_ate": int(pw["ever_ate"].sum()),
        "never_ate": int(never_ate.sum()),
        "misses_total": int(pw["misses"].sum()),
        "empty_steps_total": int(pw["empty_steps"].sum()),
        "miss_rate_mean": float(np.mean(valid_miss)) if valid_miss.size > 0 else None,
        "miss_rate_worlds": int(valid_miss.size),
        "clipped_total": int(clipped_total.sum()),
        "clipped_worlds": int(np.sum(clipped_total > 0)),
        "both_contexts_count": int(both_all.sum()),
        "both_contexts_rate": float(np.mean(both_all)),
        "cumulative_mean": cumulative.mean(axis=0).tolist(),
    }

    if snapshot_steps is not None:
        clipped_snap = np.asarray(res["clipped"][:, :snapshot_steps], dtype=np.int64).sum(axis=1)
        both_snap = both_contexts(res, steps=snapshot_steps).astype(np.int64)
        per_pair["clipped_14"] = clipped_snap
        per_pair["both_contexts_14"] = both_snap
        summary["clipped_14_total"] = int(clipped_snap.sum())
        summary["clipped_14_worlds"] = int(np.sum(clipped_snap > 0))
        summary["both_contexts_14_count"] = int(both_snap.sum())
        summary["both_contexts_14_rate"] = float(np.mean(both_snap))
        summary["alive_at_14"] = int(np.asarray(res["alive"][:, snapshot_steps - 1], dtype=bool).sum())

    return per_pair, summary
