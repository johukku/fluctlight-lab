"""Statistics, sizing, input checks, and fixed-observation probes for experiment 11."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import math
import numpy as np

from fluctlight.forager_metrics import per_world

GAINS = (0.25, 1.0, 2.0, 4.0)
GAIN_LABELS = ("0.25", "1", "2", "4")
CONDITION_SPECS = (
    ("F_0.25", "0.25", 0.25, False),
    ("L_0.25", "0.25", 0.25, True),
    ("F_1", "1", 1.0, False),
    ("L_1", "1", 1.0, True),
    ("F_2", "2", 2.0, False),
    ("L_2", "2", 2.0, True),
    ("F_4", "4", 4.0, False),
    ("L_4", "4", 4.0, True),
)
BASE_WEIGHTS = (1.5, 2.5, -3.0, 0.0, 0.0, 0.0)
GAIN_WEIGHT_CLIP = 16.0
CHECKPOINT_STEPS = (14, 32, 64, 96)
SNAPSHOT_STEP = 14
PROBE_BODY = 6.0
PROBE_RESERVE = 2.0
PROBE_H = 0.4
PROBE_S = 0.2

BOOT_SEED = 110917
BOOT_RESAMPLES = 20000
BOOT_CHUNK = 200
CI_PERCENTILES = (0.625, 99.375)
HALFWIDTH_Z = 2.50
CONFIRM_MIN_N = 256
CONFIRM_MAX_N = 2048
CONFIRM_STEP_N = 64
PRACTICAL_BOUND = 3.0

PILOT_N = 128
DRY_N = 2
SEED_BASES = {
    "dry": 18_000_000,
    "pilot": 19_000_000,
    "confirm": 20_000_000,
}
_STAGE_SEED_SPAN = 1_000_000


def gain_label(gain: float) -> str:
    return f"{float(gain):g}"


def init_weights_for_gain(gain: float) -> np.ndarray:
    """Return initial float32[6] weights g * (1.5, 2.5, -3.0, 0, 0, 0)."""
    if isinstance(gain, (bool, np.bool_)):
        raise ValueError("gain must be a finite positive real number")
    g = float(gain)
    if not math.isfinite(g) or g <= 0.0:
        raise ValueError(f"gain must be finite and positive, got {gain!r}")
    base = np.array(BASE_WEIGHTS, dtype=np.float32)
    return base if g == 1.0 else (base * np.float32(g)).astype(np.float32)


def make_seeds(stage: str, n_maps: int) -> np.ndarray:
    """Return 0-indexed disjoint seeds base + i for the given stage."""
    if stage not in SEED_BASES:
        raise ValueError(f"Unknown stage: {stage!r}. Expected one of {tuple(SEED_BASES)}.")
    if isinstance(n_maps, (bool, np.bool_)) or not isinstance(n_maps, (int, np.integer)):
        raise ValueError("n_maps must be a positive integer")
    n = int(n_maps)
    if n < 1 or n > _STAGE_SEED_SPAN:
        raise ValueError(f"n_maps must be in [1, {_STAGE_SEED_SPAN}], got {n}")
    return SEED_BASES[stage] + np.arange(n, dtype=np.int64)


def _hash_rows(arr: np.ndarray) -> set[bytes]:
    return {
        hashlib.blake2b(np.ascontiguousarray(row).tobytes(), digest_size=16).digest()
        for row in arr
    }


def check_unique_inputs(
    seeds: np.ndarray,
    foods: np.ndarray,
    noises: np.ndarray,
    *,
    other_seeds: np.ndarray | None = None,
    other_foods: np.ndarray | None = None,
    other_noises: np.ndarray | None = None,
) -> dict:
    """Verify valid world shapes, finiteness, empty start cell, and zero duplicates within/across stages."""
    s = np.asarray(seeds, dtype=np.int64)
    f_arr = np.asarray(foods)
    n_arr = np.asarray(noises)

    if s.ndim != 1 or s.size < 1:
        raise ValueError("seeds must be a non-empty 1D array")
    n = int(s.size)
    if f_arr.shape != (n, 16, 16):
        raise ValueError(f"Expected foods of shape ({n}, 16, 16), got {f_arr.shape}")
    if n_arr.ndim != 3 or n_arr.shape[0] != n or n_arr.shape[1] < 1 or n_arr.shape[2] != 5:
        raise ValueError(f"Expected noises of shape ({n}, T>=1, 5), got {n_arr.shape}")
    if not (np.isfinite(f_arr).all() and np.isfinite(n_arr).all()):
        raise ValueError("Non-finite values in generated worlds")
    if np.any(f_arr[:, 8, 8] != 0.0):
        raise ValueError("Start cell (8, 8) must be empty on all maps")
    if not np.all((f_arr == 0.0) | (f_arr == 3.0)):
        raise ValueError("Food cells must be 0.0 or 3.0")

    unique_seeds = int(np.unique(s).size)
    if unique_seeds != n:
        raise ValueError(f"Duplicate seeds detected: {unique_seeds} unique out of {n}")

    map_hashes = _hash_rows(f_arr)
    noise_hashes = _hash_rows(n_arr)
    if len(map_hashes) != n:
        raise ValueError(f"Duplicate food maps detected: {len(map_hashes)} unique out of {n}")
    if len(noise_hashes) != n:
        raise ValueError(f"Duplicate noise arrays detected: {len(noise_hashes)} unique out of {n}")

    cross_checked = False
    cross_maps_checked = False
    if other_seeds is not None:
        os_arr = np.asarray(other_seeds, dtype=np.int64)
        if os_arr.ndim != 1 or os_arr.size < 1:
            raise ValueError("other_seeds must be a non-empty 1D array")
        overlap = np.intersect1d(s, os_arr)
        if overlap.size > 0:
            raise ValueError(f"Seed overlap across stages detected: {overlap[:5].tolist()}")
        cross_checked = True

    if other_foods is not None:
        of_arr = np.asarray(other_foods)
        if of_arr.ndim != 3 or of_arr.shape[1:] != (16, 16):
            raise ValueError("other_foods must have shape (M, 16, 16)")
        other_map_hashes = _hash_rows(of_arr)
        if map_hashes & other_map_hashes:
            raise ValueError("Duplicate food maps detected across stages")
        cross_maps_checked = True

    if other_noises is not None:
        on_arr = np.asarray(other_noises)
        if on_arr.ndim != 3 or on_arr.shape[2] != 5:
            raise ValueError("other_noises must have shape (M, T, 5)")
        if on_arr.shape[1] == n_arr.shape[1]:
            other_noise_hashes = _hash_rows(on_arr)
            if noise_hashes & other_noise_hashes:
                raise ValueError("Duplicate noise arrays detected across stages")

    return {
        "passed": True,
        "n_maps": n,
        "unique_seeds": unique_seeds,
        "unique_maps": len(map_hashes),
        "unique_noises": len(noise_hashes),
        "cross_stage_seeds_checked": cross_checked,
        "cross_stage_maps_checked": cross_maps_checked,
    }


def _softmax_last(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def probe_fixed_observations(weights: np.ndarray) -> dict[str, np.ndarray]:
    """Evaluate fixed-observation probabilities (B=6, S=2, no walls) for 6-weight vector(s)."""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim < 1 or w.shape[-1] != 6:
        raise ValueError("Expected weights with trailing dimension 6")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite")

    move_food = w[..., 0] + PROBE_H * w[..., 4] + PROBE_S * w[..., 5]
    eat_empty = w[..., 3]
    eat_food = w[..., 1] + w[..., 3] + PROBE_H * w[..., 4] + PROBE_S * w[..., 5]
    zero = np.zeros_like(move_food)

    p_right_only = _softmax_last(np.stack([zero, move_food, zero, zero, eat_empty], axis=-1))[..., 1]
    p_here_only = _softmax_last(np.stack([zero, zero, zero, zero, eat_food], axis=-1))[..., 4]
    p_here_right = _softmax_last(np.stack([zero, move_food, zero, zero, eat_food], axis=-1))[..., 4]
    p_here_all4 = _softmax_last(
        np.stack([move_food, move_food, move_food, move_food, eat_food], axis=-1)
    )[..., 4]
    p_empty = _softmax_last(np.stack([zero, zero, zero, zero, eat_empty], axis=-1))

    return {
        "move_food_logit": move_food,
        "eat_intercept": eat_empty,
        "right_only_right": p_right_only,
        "here_only_eat": p_here_only,
        "here_and_right_eat": p_here_right,
        "here_and_all4_eat": p_here_all4,
        "empty_move": p_empty[..., 1],
        "empty_eat": p_empty[..., 4],
    }


def last_valid_indices(action: np.ndarray) -> np.ndarray:
    """Return 0-based index of the last valid (action >= 0) step for each world."""
    act = np.asarray(action)
    if act.ndim != 2 or act.shape[0] < 1 or act.shape[1] < 1:
        raise ValueError("action must be a non-empty 2D array [world, time]")
    valid = act >= 0
    if not np.all(valid[:, 0]):
        raise ValueError("Every world must have a valid initial action at t=0")
    if act.shape[1] > 1 and np.any((~valid[:, :-1]) & valid[:, 1:]):
        raise ValueError("Valid action cannot reappear after post-death action == -1")
    return (valid.sum(axis=1) - 1).astype(np.int64)


def summarize_vector(values: np.ndarray, *, allow_nan: bool = False) -> dict:
    """Return mean, sample SD, and median for a 1D vector."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError("Expected non-empty 1D array")
    if allow_nan:
        if np.any(np.isinf(arr)):
            raise ValueError("Vector contains infinite values")
        vals = arr[~np.isnan(arr)]
        valid_n = int(vals.size)
        if valid_n == 0:
            return {"valid_n": 0, "mean": None, "sd": None, "median": None}
        sd = float(np.std(vals, ddof=1)) if valid_n > 1 else 0.0
        return {
            "valid_n": valid_n,
            "mean": float(np.mean(vals)),
            "sd": sd,
            "median": float(np.median(vals)),
        }
    if not np.all(np.isfinite(arr)):
        raise ValueError("Expected finite 1D array")
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "mean": float(np.mean(arr)),
        "sd": sd,
        "median": float(np.median(arr)),
    }


def _summarize_probes_snapshot(
    weights_snap: np.ndarray, *, init_move_logit: float
) -> tuple[dict[str, np.ndarray], dict]:
    pr = probe_fixed_observations(weights_snap)
    delta_move = pr["move_food_logit"] - float(init_move_logit)
    per_map = {
        "move_logit": pr["move_food_logit"],
        "move_logit_delta": delta_move,
        "w3": pr["eat_intercept"],
        "p_right_only": pr["right_only_right"],
        "p_here_only": pr["here_only_eat"],
        "p_here_right": pr["here_and_right_eat"],
        "p_here_all4": pr["here_and_all4_eat"],
    }
    w_f64 = np.asarray(weights_snap, dtype=np.float64)
    summary = {
        "move_food_logit": summarize_vector(pr["move_food_logit"]),
        "move_food_logit_delta": summarize_vector(delta_move),
        "w3": summarize_vector(pr["eat_intercept"]),
        "weights": {f"w{j}": summarize_vector(w_f64[:, j]) for j in range(6)},
        "probes": {
            "right_only_right": summarize_vector(pr["right_only_right"]),
            "here_only_eat": summarize_vector(pr["here_only_eat"]),
            "here_and_right_eat": summarize_vector(pr["here_and_right_eat"]),
            "here_and_all4_eat": summarize_vector(pr["here_and_all4_eat"]),
            "empty_move": summarize_vector(pr["empty_move"]),
            "empty_eat": summarize_vector(pr["empty_eat"]),
        },
    }
    return per_map, summary


def summarize_condition(
    res: Mapping,
    *,
    gain: float,
    learn: bool,
    weight_clip: float = GAIN_WEIGHT_CLIP,
) -> tuple[dict[str, np.ndarray], dict]:
    """Compute per-map arrays and aggregate summary for one condition."""
    pw = per_world(res)
    action = np.asarray(res["action"])
    alive = np.asarray(res["alive"], dtype=bool)
    eaten = np.asarray(res["eaten"], dtype=np.float64)
    clipped = np.asarray(res["clipped"], dtype=np.int64)
    weights = np.asarray(res["weights"], dtype=np.float32)
    raw_weights = np.asarray(res["raw_weights"], dtype=np.float32)

    n, steps = action.shape
    alive_before = np.concatenate([np.ones((n, 1), dtype=bool), alive[:, :-1]], axis=1)
    last_idx = last_valid_indices(action)
    last_step = last_idx + 1

    died = (1 - pw["survived"]).astype(np.int64)
    never_ate = (1 - pw["ever_ate"]).astype(np.int64)
    clipped_total = clipped.sum(axis=1)
    clipped_steps = (clipped > 0).sum(axis=1).astype(np.int64)

    live_mask3 = alive_before[:, :, None]
    clipped_pos = (live_mask3 & (raw_weights > weights)).sum(axis=(1, 2)).astype(np.int64)
    clipped_neg = (live_mask3 & (raw_weights < weights)).sum(axis=(1, 2)).astype(np.int64)

    cumulative = np.cumsum(np.where(alive_before, eaten, 0.0), axis=1)
    checkpoints_summary = {}
    per_map: dict[str, np.ndarray] = {
        **pw,
        "died": died,
        "never_ate": never_ate,
        "last_step": last_step,
        "clipped_total": clipped_total,
        "clipped_steps": clipped_steps,
        "clipped_pos": clipped_pos,
        "clipped_neg": clipped_neg,
    }
    for cp in CHECKPOINT_STEPS:
        if cp <= steps:
            col = cumulative[:, cp - 1]
            per_map[f"cum{cp}"] = col
            checkpoints_summary[str(cp)] = summarize_vector(col)

    init_w = init_weights_for_gain(gain)
    init_move_logit = float(init_w[0])

    s14_idx = min(SNAPSHOT_STEP, steps) - 1
    w_s14 = weights[:, s14_idx, :]
    w_end = weights[np.arange(n), last_idx, :]

    s14_pm, s14_sum = _summarize_probes_snapshot(w_s14, init_move_logit=init_move_logit)
    end_pm, end_sum = _summarize_probes_snapshot(w_end, init_move_logit=init_move_logit)
    for k, v in s14_pm.items():
        per_map[f"s14_{k}"] = v
    for k, v in end_pm.items():
        per_map[f"end_{k}"] = v

    miss_sum = summarize_vector(pw["miss_rate"], allow_nan=True)

    summary = {
        "gain": float(gain),
        "learn": bool(learn),
        "weight_clip": float(weight_clip) if learn else None,
        "init_weights": init_w.tolist(),
        "n": int(n),
        "mean": float(np.mean(pw["intake"])),
        "sd": float(np.std(pw["intake"], ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(pw["intake"])),
        "survivors": int(pw["survived"].sum()),
        "survival_rate": float(np.mean(pw["survived"])),
        "died": int(died.sum()),
        "death_rate": float(np.mean(died)),
        "ever_ate": int(pw["ever_ate"].sum()),
        "never_ate": int(never_ate.sum()),
        "never_ate_rate": float(np.mean(never_ate)),
        "last_step": summarize_vector(last_step),
        "misses_total": int(pw["misses"].sum()),
        "empty_steps_total": int(pw["empty_steps"].sum()),
        "miss_rate_mean": miss_sum["mean"],
        "miss_rate_sd": miss_sum["sd"],
        "miss_rate_median": miss_sum["median"],
        "miss_rate_worlds": miss_sum["valid_n"],
        "clipped_total": int(clipped_total.sum()),
        "clipped_steps_total": int(clipped_steps.sum()),
        "clipped_worlds": int(np.sum(clipped_total > 0)),
        "clipped_pos_total": int(clipped_pos.sum()),
        "clipped_neg_total": int(clipped_neg.sum()),
        "max_abs_raw_weight": float(np.max(np.abs(raw_weights))),
        "cumulative_checkpoints": checkpoints_summary,
        "cumulative_mean": cumulative.mean(axis=0).tolist(),
        "step14": s14_sum,
        "last_valid": end_sum,
    }
    return per_map, summary


def summarize_cumulative_diffs(
    per_map_by_cond: Mapping[str, Mapping[str, np.ndarray]],
    steps: int,
) -> dict[str, dict[str, dict]]:
    """Summarize paired cumulative intake differences L(g) - F(g) at 14, 32, 64, 96 steps."""
    out: dict[str, dict[str, dict]] = {}
    for label in GAIN_LABELS:
        by_cp: dict[str, dict] = {}
        for cp in CHECKPOINT_STEPS:
            if cp <= steps:
                d = (
                    np.asarray(per_map_by_cond[f"L_{label}"][f"cum{cp}"], dtype=np.float64)
                    - np.asarray(per_map_by_cond[f"F_{label}"][f"cum{cp}"], dtype=np.float64)
                )
                by_cp[str(cp)] = {
                    **summarize_vector(d),
                    "positive": int(np.sum(d > 0.0)),
                    "tied": int(np.sum(d == 0.0)),
                    "negative": int(np.sum(d < 0.0)),
                }
        out[label] = by_cp
    return out


def choose_confirm_n(sds: Mapping[str, float] | Sequence[float]) -> dict:
    """Compute confirm map count 64*ceil((2.50*s)^2/64) clamped to [256, 2048]."""
    if isinstance(sds, Mapping):
        if set(sds.keys()) != set(GAIN_LABELS):
            raise ValueError(f"sds mapping must have exact keys {GAIN_LABELS}")
        ordered = {label: float(sds[label]) for label in GAIN_LABELS}
    elif isinstance(sds, Sequence) and not isinstance(sds, (str, bytes)):
        if len(sds) != len(GAIN_LABELS):
            raise ValueError(f"sds sequence must have length {len(GAIN_LABELS)}")
        ordered = {label: float(val) for label, val in zip(GAIN_LABELS, sds, strict=True)}
    else:
        raise ValueError("sds must be a mapping or sequence of 4 finite non-negative floats")

    for label, val in ordered.items():
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"SD for gain {label} must be finite and non-negative, got {val!r}")

    max_sd = max(ordered.values())
    raw_n = CONFIRM_STEP_N * math.ceil(((HALFWIDTH_Z * max_sd) ** 2) / float(CONFIRM_STEP_N))
    confirm_n = max(CONFIRM_MIN_N, min(CONFIRM_MAX_N, int(raw_n)))
    halfwidth = HALFWIDTH_Z * max_sd / math.sqrt(confirm_n)
    adequate = bool(halfwidth <= 1.0)
    return {
        "sds": ordered,
        "max_sd": float(max_sd),
        "z": float(HALFWIDTH_Z),
        "raw_n": int(raw_n),
        "confirm_n": int(confirm_n),
        "predicted_halfwidth": float(halfwidth),
        "adequate": adequate,
        "precision_shortfall": not adequate,
    }


def _validate_diffs(diffs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    if not isinstance(diffs, Mapping) or set(diffs.keys()) != set(GAIN_LABELS):
        raise ValueError(f"diffs must be a mapping with exact keys {GAIN_LABELS}")
    arrays: dict[str, np.ndarray] = {}
    expected_n: int | None = None
    for label in GAIN_LABELS:
        arr = np.asarray(diffs[label], dtype=np.float64)
        if arr.ndim != 1 or arr.size < 2:
            raise ValueError(f"diff[{label!r}] must be a 1D array with N>=2")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"diff[{label!r}] must contain only finite values")
        if expected_n is None:
            expected_n = int(arr.size)
        elif int(arr.size) != expected_n:
            raise ValueError("All 4 gain difference arrays must have the same length")
        arrays[label] = arr
    return arrays


def _sample_direction(mean: float) -> str:
    if mean > 0.0:
        return "positive"
    if mean < 0.0:
        return "negative"
    return "zero"


def compare(diffs: Mapping[str, np.ndarray]) -> dict:
    """Simultaneous 4-gain paired percentile bootstrap (98.75% each, Bonferroni ~95%, seed 110917)."""
    arrays = _validate_diffs(diffs)
    n = int(arrays[GAIN_LABELS[0]].size)

    rng = np.random.default_rng(BOOT_SEED)
    boot = {label: np.empty(BOOT_RESAMPLES, dtype=np.float64) for label in GAIN_LABELS}
    for start in range(0, BOOT_RESAMPLES, BOOT_CHUNK):
        end = min(start + BOOT_CHUNK, BOOT_RESAMPLES)
        idx = rng.integers(0, n, size=(end - start, n))
        for label in GAIN_LABELS:
            boot[label][start:end] = arrays[label][idx].mean(axis=1)

    by_gain: dict[str, dict] = {}
    for label in GAIN_LABELS:
        x = arrays[label]
        mean = float(np.mean(x))
        sd = float(np.std(x, ddof=1))
        median = float(np.median(x))
        lo, hi = (float(v) for v in np.percentile(boot[label], CI_PERCENTILES, method="linear"))
        degenerate = bool(np.all(x == x[0]))
        note = (
            "All paired differences are identical; degenerate interval does not establish population equivalence or superiority."
            if degenerate
            else None
        )

        if degenerate:
            sign_verdict = "inconclusive"
        elif lo > 0.0:
            sign_verdict = "positive"
        elif hi < 0.0:
            sign_verdict = "negative"
        else:
            sign_verdict = "inconclusive"

        entry: dict = {
            "n": n,
            "mean": mean,
            "sd": sd,
            "median": median,
            "positive": int(np.sum(x > 0.0)),
            "tied": int(np.sum(x == 0.0)),
            "negative": int(np.sum(x < 0.0)),
            "ci": [lo, hi],
            "degenerate": degenerate,
            "note": note,
            "sample_direction": _sample_direction(mean),
            "sign_verdict": sign_verdict,
        }
        if label in ("0.25", "1"):
            entry["direction_prediction_met"] = bool(mean > 0.0)
        else:
            if degenerate:
                bound_verdict = "inconclusive"
            elif lo > -PRACTICAL_BOUND and hi < PRACTICAL_BOUND:
                bound_verdict = "within_bound"
            elif lo >= PRACTICAL_BOUND or hi <= -PRACTICAL_BOUND:
                bound_verdict = "refuted"
            else:
                bound_verdict = "inconclusive"
            entry["practical_bound_verdict"] = bound_verdict
        by_gain[label] = entry

    l1, u1 = by_gain["1"]["ci"]
    l4, u4 = by_gain["4"]["ci"]
    cons_lo = float(l4 - u1)
    cons_hi = float(u4 - l1)
    point_4_minus_1 = float(by_gain["4"]["mean"] - by_gain["1"]["mean"])
    any_deg = by_gain["4"]["degenerate"] or by_gain["1"]["degenerate"]
    if any_deg:
        contrast_verdict = "inconclusive"
    elif cons_hi < 0.0:
        contrast_verdict = "smaller_at_4"
    elif cons_lo > 0.0:
        contrast_verdict = "larger_at_4"
    else:
        contrast_verdict = "inconclusive"

    return {
        "by_gain": by_gain,
        "delta_4_minus_1": {
            "point_estimate": point_4_minus_1,
            "conservative_interval": [cons_lo, cons_hi],
            "verdict": contrast_verdict,
            "degenerate": bool(any_deg),
        },
        "bootstrap_seed": BOOT_SEED,
        "bootstrap_repeats": BOOT_RESAMPLES,
        "percentiles": list(CI_PERCENTILES),
        "ci_level": 0.9875,
        "family_level_bonferroni": 0.95,
    }
