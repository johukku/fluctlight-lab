"""Independent pure-NumPy vectorized reference checker for experiments 14-15A."""
from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np

_MODES = ("learn", "blind", "fixed", "free", "direct")
_GATES = ("off", "hunger", "constant")
_INT_KEYS = ("look", "side", "seen")
_VEC_KEYS = ("weights", "trace")
_FLOAT_KEYS = ("body", "reserve", "eaten", "spent", "food_total", "baseline", "p_look", "p_right") + _VEC_KEYS
_F32 = np.float32
_ZERO, _ONE, _TEN, _COST, _CLIP = _F32(0.0), _F32(1.0), _F32(10.0), _F32(0.5625), _F32(16.0)
_CONST_GATE = _F32(0.4)
_State = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    pos = x >= _ZERO
    z = np.exp(np.where(pos, -x, x)).astype(_F32)
    return np.where(pos, _ONE / (_ONE + z), z / (_ONE + z)).astype(_F32)


def _step(
    st: _State, active: np.ndarray, intake: np.ndarray, score: np.ndarray, is_fixed: bool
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
    mod = old_h * old_h - new_h * new_h - baseline
    trace_new = _F32(0.8) * trace + score
    base_new = baseline + _F32(0.1) * mod
    w_new = w if is_fixed else np.clip(w + (_F32(1.5) * mod)[:, None] * trace_new, -_CLIP, _CLIP)
    act2 = active[:, None]
    nxt = (
        np.where(active, b_new, body), np.where(active, s_new, reserve),
        np.where(active, ~died, alive), np.where(act2, w_new, w),
        np.where(active, base_new, baseline), np.where(act2, trace_new, trace),
    )
    return nxt, np.where(active, spent, _ZERO)


def _validate_pm1(arr: np.ndarray, name: str) -> np.ndarray:
    raw = np.asarray(arr)
    ok = raw.ndim == 2 and raw.shape[0] >= 1 and 1 <= raw.shape[1] <= 32
    if not (ok and np.issubdtype(raw.dtype, np.integer) and bool(np.all((raw == 1) | (raw == -1)))):
        raise ValueError(f"Expected integer {name}[N>=1, 1<=R<=32] with values in {{-1, +1}}")
    return raw.astype(np.int32, copy=False)


def check_batch(
    target: np.ndarray, cue: np.ndarray, noise: np.ndarray, mode: str,
    res: Mapping[str, np.ndarray], *, tol: float = 5e-5, gate: str = "off",
) -> float:
    """Independently rebuild N trajectories in pure NumPy and return max abs float error."""
    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError(f"Unknown mode: {mode!r}. Expected one of {_MODES}.")
    if not isinstance(gate, str) or gate not in _GATES:
        raise ValueError(f"Unknown gate: {gate!r}. Expected one of {_GATES}.")
    if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, (int, float, np.integer, np.floating)):
        raise ValueError(f"tol must be finite and non-negative, got {tol!r}")
    tol_val = float(tol)
    if not math.isfinite(tol_val) or tol_val < 0.0 or not isinstance(res, Mapping):
        raise ValueError("Invalid tol or non-mapping res")

    target_arr, cue_arr = _validate_pm1(target, "target"), _validate_pm1(cue, "cue")
    if cue_arr.shape != target_arr.shape:
        raise ValueError(f"Shape mismatch: target {target_arr.shape} != cue {cue_arr.shape}")
    n, n_rooms = target_arr.shape

    noise_raw = np.asarray(noise)
    is_real = np.issubdtype(noise_raw.dtype, np.floating) or np.issubdtype(noise_raw.dtype, np.integer)
    if noise_raw.shape != (n, n_rooms, 2) or not is_real:
        raise ValueError(f"Expected real noise[{n}, {n_rooms}, 2]")
    noise_arr = np.asarray(noise_raw, dtype=_F32)
    if not np.isfinite(noise_arr).all():
        raise ValueError("noise contains non-finite values")

    dim = 3 if gate == "off" else 4
    got: dict[str, np.ndarray] = {}
    for key in (*_INT_KEYS, "alive", *_FLOAT_KEYS):
        if key not in res:
            raise ValueError(f"Missing required key {key!r}")
        arr = np.asarray(res[key])
        exp_shape = (n, n_rooms, dim) if key in _VEC_KEYS else (n, n_rooms)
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
    z1, zv = np.zeros(n, dtype=_F32), np.zeros((n, dim), dtype=_F32)
    st: _State = (
        np.full(n, _F32(6.0), dtype=_F32), np.full(n, _F32(2.0), dtype=_F32),
        np.ones(n, dtype=bool), zv.copy(), z1.copy(), zv.copy(),
    )
    food_total = np.full(n, _F32(3.0 * n_rooms), dtype=_F32)
    cum_eaten, cum_spent = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    init_energy, max_err = np.full(n, 3.0 * n_rooms + 8.0), 0.0

    for r in range(n_rooms):
        alive_gate = st[2].copy()
        if mode == "direct":
            p_look, look, score1 = z1, np.where(alive_gate, np.int32(0), np.int32(-1)), zv
        else:
            if gate == "off":
                logit_look = st[3][:, 0]
            else:
                h = _CONST_GATE if gate == "constant" else np.maximum(_ZERO, _ONE - st[0] / _TEN)
                logit_look = st[3][:, 0] + st[3][:, 3] * h
            p_look = np.where(alive_gate, _sigmoid(logit_look), _ZERO)
            look = np.where(alive_gate, (logit_look + noise_arr[:, r, 0] > _ZERO).astype(np.int32), np.int32(-1))
            diff1 = look.astype(_F32) - p_look
            score1 = np.zeros((n, dim), dtype=_F32)
            score1[:, 0] = np.where(alive_gate, diff1, _ZERO)
            if gate != "off":
                score1[:, 3] = np.where(alive_gate, diff1 * h, _ZERO)
        st, sp1 = _step(st, alive_gate, z1, score1, is_fixed)
        st, sp2 = _step(st, st[2] & (look == 1) & (mode != "free"), z1, zv, is_fixed)

        alive_choice = st[2].copy()
        seen = np.where(alive_choice & (look == 1) & (mode != "blind"), cue_arr[:, r], np.int32(0))
        seen_f = seen.astype(_F32)
        logit = st[3][:, 1] + seen_f * st[3][:, 2]
        p_right = np.where(alive_choice, _sigmoid(logit), _ZERO)
        side = np.where(alive_choice, (logit + noise_arr[:, r, 1] > _ZERO).astype(np.int32), np.int32(-1))
        diff = side.astype(_F32) - p_right
        score3 = np.zeros((n, dim), dtype=_F32)
        score3[:, 1], score3[:, 2] = np.where(alive_choice, diff, _ZERO), np.where(alive_choice, diff * seen_f, _ZERO)
        eaten = np.where(alive_choice & ((2 * side - 1) == target_arr[:, r]), _F32(3.0), _ZERO)
        food_total = food_total - eaten
        st, sp3 = _step(st, alive_choice, eaten, score3, is_fixed)
        body, reserve, alive, w, baseline, trace = st
        spent = sp1 + sp2 + sp3

        for k, exp in (
            ("look", look), ("side", side), ("seen", seen), ("alive", alive),
            ("body", body), ("reserve", reserve), ("eaten", eaten), ("spent", spent), ("food_total", food_total),
        ):
            _check(np.array_equal(got[k][:, r], exp), f"r={r}: {k} mismatch")
        dead_gate = ~alive_gate
        if np.any(dead_gate):
            _check(bool(np.all(got["p_look"][dead_gate, r] == _ZERO)), f"r={r}: dead p_look")
            if r > 0:
                for k in ("baseline", "weights", "trace", "food_total"):
                    _check(np.array_equal(got[k][dead_gate, r], got[k][dead_gate, r - 1]), f"r={r}: dead {k} mutated")
        if np.any(~alive_choice):
            _check(bool(np.all(got["p_right"][~alive_choice, r] == _ZERO)), f"r={r}: dead p_right")
        if mode == "direct":
            _check(bool(np.all(got["p_look"][:, r] == _ZERO)), f"r={r}: direct p_look nonzero")
            if gate != "off":
                _check(bool(np.all(got["weights"][:, r, 3] == _ZERO)), f"r={r}: direct gate weight nonzero")
                _check(bool(np.all(got["trace"][:, r, 3] == _ZERO)), f"r={r}: direct gate trace nonzero")
        if is_fixed:
            _check(bool(np.all(got["weights"][:, r] == _ZERO)), f"r={r}: fixed weights mutated")
        for k, exp in (("p_look", p_look), ("p_right", p_right), ("baseline", baseline), ("weights", w), ("trace", trace)):
            err = float(np.max(np.abs(got[k][:, r] - exp)))
            _check(err <= tol_val, f"r={r}: {k} max err={err} > {tol_val}")
            max_err = max(max_err, err)

        cum_eaten += got["eaten"][:, r].astype(np.float64)
        cum_spent += got["spent"][:, r].astype(np.float64)
        b64, s64, f64 = (got[k][:, r].astype(np.float64) for k in ("body", "reserve", "food_total"))
        _check(np.array_equal(f64 + b64 + s64 + cum_spent, init_energy), f"r={r}: world energy imbalance")
        _check(np.array_equal(b64 + s64, 8.0 + cum_eaten - cum_spent), f"r={r}: agent energy imbalance")
        _check(np.array_equal(f64, 3.0 * n_rooms - cum_eaten), f"r={r}: food conservation imbalance")

    return float(max_err)
