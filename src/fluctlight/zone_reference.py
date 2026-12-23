"""Independent pure-NumPy vectorized reference checker for experiment 15B."""
from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np

_ECOLOGIES = ("equal", "risk")
_MODES = ("off", "progress", "error", "fixed")
_INT_2D_KEYS = ("gate", "side", "seen")
_INT_3D_KEYS = ("visits",)
_INT_KEYS = _INT_2D_KEYS + _INT_3D_KEYS
_PHYS_KEYS = ("body", "reserve", "eaten", "spent", "food_total")
_APPROX_2D_KEYS = ("baseline", "progress", "error")
_APPROX_6D_KEYS = ("weights", "trace")
_APPROX_3D_KEYS = ("theta", "held")
_FLOAT_KEYS = _PHYS_KEYS + _APPROX_2D_KEYS + _APPROX_6D_KEYS + _APPROX_3D_KEYS
_F32 = np.float32
_ZERO, _ONE, _TEN, _COST, _CLIP = _F32(0.0), _F32(1.0), _F32(10.0), _F32(0.5625), _F32(16.0)
_State = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    pos = x >= _ZERO
    z = np.exp(np.where(pos, -x, x)).astype(_F32)
    return np.where(pos, _ONE / (_ONE + z), z / (_ONE + z)).astype(_F32)


def _softmax3(x: np.ndarray) -> np.ndarray:
    shifted = (x - np.max(x, axis=-1, keepdims=True)).astype(_F32)
    ex = np.exp(shifted).astype(_F32)
    return (ex / np.sum(ex, axis=-1, keepdims=True)).astype(_F32)


def _step(
    st: _State,
    active: np.ndarray,
    intake: np.ndarray,
    score: np.ndarray,
    bonus: np.ndarray,
    is_fixed: bool,
) -> tuple[_State, np.ndarray]:
    body, reserve, alive, w, baseline, trace = st
    old_h = np.maximum(_ZERO, _ONE - body / _TEN)
    to_body = np.minimum(intake, np.maximum(_TEN - body, _ZERO))
    b_eat, s_eat = body + to_body, reserve + (intake - to_body)
    total = b_eat + s_eat
    spent = np.minimum(total, _COST)
    after = b_eat - spent
    transfer = np.minimum(s_eat, np.maximum(_ONE - after, _ZERO))
    died = total <= _COST
    b_new = np.where(died, _ZERO, after + transfer)
    s_new = np.where(died, _ZERO, s_eat - transfer)
    new_h = np.maximum(_ZERO, _ONE - b_new / _TEN)
    mod = old_h * old_h - new_h * new_h + bonus - baseline
    trace_new = _F32(0.8) * trace + score
    base_new = baseline + _F32(0.1) * mod
    w_new = w if is_fixed else np.clip(w + (_F32(1.5) * mod)[:, None] * trace_new, -_CLIP, _CLIP)
    act2 = active[:, None]
    nxt = (
        np.where(active, b_new, body),
        np.where(active, s_new, reserve),
        np.where(active, ~died, alive),
        np.where(act2, w_new, w),
        np.where(active, base_new, baseline),
        np.where(act2, trace_new, trace),
    )
    return nxt, np.where(active, spent, _ZERO)


def _validate_roles(roles: np.ndarray) -> np.ndarray:
    raw = np.asarray(roles)
    if not (raw.ndim == 2 and raw.shape[0] >= 1 and raw.shape[1] == 3 and np.issubdtype(raw.dtype, np.integer)):
        raise ValueError("Expected integer roles[N>=1, 3]")
    expected = np.array([0, 1, 2], dtype=raw.dtype)
    if not bool(np.all(np.sort(raw, axis=1) == expected)):
        raise ValueError("Each row of roles must be a permutation of (0, 1, 2)")
    return raw.astype(np.int32, copy=False)


def _validate_marks(marks: np.ndarray, n: int) -> np.ndarray:
    raw = np.asarray(marks)
    ok = raw.ndim == 2 and raw.shape[0] == n and 1 <= raw.shape[1] <= 64
    if not (ok and np.issubdtype(raw.dtype, np.integer) and bool(np.all((raw == 1) | (raw == -1)))):
        raise ValueError(f"Expected integer marks[{n}, 1<=T<=64] with values in {{-1, +1}}")
    return raw.astype(np.int32, copy=False)


def _validate_outcomes(outcomes: np.ndarray, roles_arr: np.ndarray, n: int, n_rooms: int) -> np.ndarray:
    raw = np.asarray(outcomes)
    if raw.shape != (n, n_rooms, 3) or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"Expected integer outcomes[{n}, {n_rooms}, 3]")
    is_k = roles_arr[:, None, :] == 0
    valid = np.where(is_k, raw == 0, (raw == 1) | (raw == -1))
    if not bool(np.all(valid)):
        raise ValueError("Invalid outcomes: expected 0 for K gates and {-1, +1} for U/N gates")
    return raw.astype(np.int32, copy=False)


def _expected_shape(key: str, n: int, n_rooms: int) -> tuple[int, ...]:
    if key in _APPROX_6D_KEYS:
        return (n, n_rooms, 6)
    if key in _INT_3D_KEYS or key in _APPROX_3D_KEYS:
        return (n, n_rooms, 3)
    return (n, n_rooms)


def check_zones(
    roles: np.ndarray,
    marks: np.ndarray,
    outcomes: np.ndarray,
    noise: np.ndarray,
    ecology: str,
    mode: str,
    res: Mapping[str, np.ndarray],
    *,
    tol: float = 5e-5,
) -> float:
    """Independently rebuild N experiment-15B trajectories in pure NumPy and return max abs float error."""
    if not isinstance(ecology, str) or ecology not in _ECOLOGIES:
        raise ValueError(f"Unknown ecology: {ecology!r}. Expected one of {_ECOLOGIES}.")
    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError(f"Unknown mode: {mode!r}. Expected one of {_MODES}.")
    if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, (int, float, np.integer, np.floating)):
        raise ValueError(f"tol must be finite and non-negative, got {tol!r}")
    tol_val = float(tol)
    if not math.isfinite(tol_val) or tol_val < 0.0 or not isinstance(res, Mapping):
        raise ValueError("Invalid tol or non-mapping res")

    roles_arr = _validate_roles(roles)
    n = roles_arr.shape[0]
    marks_arr = _validate_marks(marks, n)
    n_rooms = marks_arr.shape[1]
    outcomes_arr = _validate_outcomes(outcomes, roles_arr, n, n_rooms)

    noise_raw = np.asarray(noise)
    is_real = np.issubdtype(noise_raw.dtype, np.floating) or np.issubdtype(noise_raw.dtype, np.integer)
    if noise_raw.shape != (n, n_rooms, 4) or not is_real:
        raise ValueError(f"Expected real noise[{n}, {n_rooms}, 4]")
    noise_arr = np.asarray(noise_raw, dtype=_F32)
    if not bool(np.isfinite(noise_arr).all()):
        raise ValueError("noise contains non-finite values")

    got: dict[str, np.ndarray] = {}
    for key in (*_INT_KEYS, "alive", *_FLOAT_KEYS):
        if key not in res:
            raise ValueError(f"Missing required key {key!r}")
        arr = np.asarray(res[key])
        exp_shape = _expected_shape(key, n, n_rooms)
        if arr.shape != exp_shape:
            raise ValueError(f"Unexpected shape for {key}: {arr.shape} != {exp_shape}")
        if key in _INT_KEYS and not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"Expected integer dtype for {key}, got {arr.dtype}")
        if key == "alive" and arr.dtype != np.bool_:
            raise ValueError(f"Expected bool dtype for alive, got {arr.dtype}")
        if key in _FLOAT_KEYS:
            if not np.issubdtype(arr.dtype, np.floating):
                raise ValueError(f"Expected floating dtype for {key}, got {arr.dtype}")
            _check(bool(np.isfinite(arr).all()), f"non-finite output in {key}")
        got[key] = arr

    is_fixed = mode == "fixed"
    is_equal = ecology == "equal"
    food_per_room = 6.75 if is_equal else 6.25
    init_food = food_per_room * n_rooms

    rows = np.arange(n)
    z1 = np.zeros(n, dtype=_F32)
    z6 = np.zeros((n, 6), dtype=_F32)
    st: _State = (
        np.full(n, _F32(6.0), dtype=_F32),
        np.full(n, _F32(2.0), dtype=_F32),
        np.ones(n, dtype=bool),
        z6.copy(),
        z1.copy(),
        z6.copy(),
    )
    theta = np.zeros((n, 3), dtype=_F32)
    held = np.zeros((n, 3), dtype=_F32)
    visits = np.zeros((n, 3), dtype=np.int32)
    food_total = np.full(n, _F32(init_food), dtype=_F32)
    cum_eaten = np.zeros(n, dtype=np.float64)
    cum_spent = np.zeros(n, dtype=np.float64)
    init_energy = np.full(n, init_food + 8.0, dtype=np.float64)
    max_err = 0.0

    for r in range(n_rooms):
        alive_gate = st[2].copy()
        probs = _softmax3(st[3][:, :3])
        g_idx = np.argmax(st[3][:, :3] + noise_arr[:, r, :3], axis=1).astype(np.int32)
        gate = np.where(alive_gate, g_idx, np.int32(-1))
        onehot = np.zeros((n, 3), dtype=_F32)
        onehot[rows, g_idx] = _ONE
        score1 = np.zeros((n, 6), dtype=_F32)
        score1[:, :3] = np.where(alive_gate[:, None], (onehot - probs).astype(_F32), _ZERO)
        st, sp1 = _step(st, alive_gate, z1, score1, z1, is_fixed)

        alive_side = st[2].copy()
        x = marks_arr[:, r]
        x_f = x.astype(_F32)
        w_g = st[3][rows, g_idx + 3]
        logit = (w_g * x_f).astype(_F32)
        right = (logit + noise_arr[:, r, 3]) > _ZERO
        side = np.where(alive_side, right.astype(np.int32), np.int32(-1))
        p_right = _sigmoid(logit)
        score2 = np.zeros((n, 6), dtype=_F32)
        score2[rows, g_idx + 3] = np.where(
            alive_side, (x_f * (right.astype(_F32) - p_right)).astype(_F32), _ZERO
        )

        y_raw = outcomes_arr[rows, r, g_idx]
        seen = np.where(alive_side, y_raw, np.int32(0))
        if is_equal:
            intake_alive = np.full(n, _F32(1.125), dtype=_F32)
        else:
            is_known = roles_arr[rows, g_idx] == 0
            match = (2 * side - 1) == y_raw
            intake_alive = np.where(is_known, _F32(1.125), np.where(match, _F32(2.0), _ZERO))
        eaten = np.where(alive_side, intake_alive, _ZERO)
        food_total = (food_total - eaten).astype(_F32)

        theta_g = theta[rows, g_idx]
        xy = (x * y_raw).astype(_F32)
        err_raw = (xy - theta_g).astype(_F32)
        error = np.where(alive_side, (err_raw * err_raw).astype(_F32), _ZERO)

        seen_before = visits[rows, g_idx] > 0
        first_visit = alive_side & ~seen_before
        later_visit = alive_side & seen_before

        v_g = held[rows, g_idx]
        theta_new_g = (theta_g + _F32(0.25) * err_raw).astype(_F32)
        n_held = np.sum(visits > 0, axis=1).astype(_F32)
        denom = np.where(later_visit, n_held, _ONE)
        d_old = (v_g - theta_g).astype(_F32)
        d_new = (v_g - theta_new_g).astype(_F32)
        prog_raw = ((d_old * d_old - d_new * d_new) / denom).astype(_F32)
        progress = np.where(later_visit, prog_raw, _ZERO)

        held[rows, g_idx] = np.where(first_visit, xy, v_g)
        theta[rows, g_idx] = np.where(later_visit, theta_new_g, theta_g)
        visits[rows, g_idx] = np.where(alive_side, visits[rows, g_idx] + np.int32(1), visits[rows, g_idx])

        if mode == "progress":
            bonus = (_F32(0.5) * progress).astype(_F32)
        elif mode == "error":
            bonus = (_F32(0.5) * error).astype(_F32)
        else:
            bonus = z1

        st, sp2 = _step(st, alive_side, eaten, score2, bonus, is_fixed)
        body, reserve, alive, w, baseline, trace = st
        spent = (sp1 + sp2).astype(_F32)

        for k, exp in (
            ("gate", gate),
            ("side", side),
            ("seen", seen),
            ("visits", visits),
            ("alive", alive),
            ("body", body),
            ("reserve", reserve),
            ("eaten", eaten),
            ("spent", spent),
            ("food_total", food_total),
        ):
            _check(np.array_equal(got[k][:, r], exp), f"r={r}: {k} mismatch")

        dead_gate = ~alive_gate
        if np.any(dead_gate) and r > 0:
            for k in ("baseline", "weights", "trace", "theta", "held", "visits", "food_total"):
                _check(np.array_equal(got[k][dead_gate, r], got[k][dead_gate, r - 1]), f"r={r}: dead {k} mutated")
        no_side = ~alive_side
        if np.any(no_side):
            _check(bool(np.all(got["progress"][no_side, r] == _ZERO)), f"r={r}: absent-side progress nonzero")
            _check(bool(np.all(got["error"][no_side, r] == _ZERO)), f"r={r}: absent-side error nonzero")
            if r > 0:
                for k in ("theta", "held", "visits", "food_total"):
                    _check(np.array_equal(got[k][no_side, r], got[k][no_side, r - 1]), f"r={r}: absent-side {k} mutated")
        if np.any(first_visit):
            _check(bool(np.all(got["progress"][first_visit, r] == _ZERO)), f"r={r}: first-visit progress nonzero")
        unvisited = visits == 0
        if np.any(unvisited):
            _check(bool(np.all(got["held"][:, r][unvisited] == _ZERO)), f"r={r}: unvisited held nonzero")
        if is_fixed:
            _check(bool(np.all(got["weights"][:, r] == _ZERO)), f"r={r}: fixed weights mutated")

        for k, exp in (
            ("baseline", baseline),
            ("progress", progress),
            ("error", error),
            ("weights", w),
            ("trace", trace),
            ("theta", theta),
            ("held", held),
        ):
            err = float(np.max(np.abs(got[k][:, r].astype(np.float64) - exp.astype(np.float64))))
            _check(err <= tol_val, f"r={r}: {k} max err={err} > {tol_val}")
            max_err = max(max_err, err)

        cum_eaten += got["eaten"][:, r].astype(np.float64)
        cum_spent += got["spent"][:, r].astype(np.float64)
        b64, s64, f64 = (got[k][:, r].astype(np.float64) for k in ("body", "reserve", "food_total"))
        _check(np.array_equal(f64 + b64 + s64 + cum_spent, init_energy), f"r={r}: world energy imbalance")
        _check(np.array_equal(b64 + s64, 8.0 + cum_eaten - cum_spent), f"r={r}: agent energy imbalance")
        _check(np.array_equal(f64, init_food - cum_eaten), f"r={r}: food conservation imbalance")

    return float(max_err)
