"""Independent pure-NumPy vectorized transition auditor for experiment 16."""
from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np

from fluctlight.zone_reference import _sigmoid, _softmax3, _step

_MODES = ("first", "sparse", "recent", "off", "fixed")
_INT_2D_KEYS = ("gate", "side", "seen", "clips")
_INT_3D_KEYS = ("visits",)
_INT_KEYS = _INT_2D_KEYS + _INT_3D_KEYS
_BOOL_KEYS = ("alive", "finite")
_PHYS_KEYS = ("body", "reserve", "eaten", "spent", "food_total")
_APPROX_2D_KEYS = ("baseline", "progress", "error", "loss", "change")
_APPROX_3D_KEYS = ("theta", "held", "probs")
_APPROX_6D_KEYS = ("weights", "trace")
_APPROX_KEYS = _APPROX_2D_KEYS + _APPROX_3D_KEYS + _APPROX_6D_KEYS
_FLOAT_KEYS = _PHYS_KEYS + _APPROX_KEYS
_ALL_KEYS = frozenset((*_INT_KEYS, *_BOOL_KEYS, *_FLOAT_KEYS))

_F32 = np.float32
_ZERO, _ONE, _TEN, _CLIP = _F32(0.0), _F32(1.0), _F32(10.0), _F32(16.0)
_INIT_BODY, _INIT_RESERVE, _INTAKE, _FOOD_PER_ROOM = _F32(6.0), _F32(2.0), _F32(1.125), _F32(6.75)
_SIDE_CONTEST_TOL = 5e-6
_MAX_ROOMS = 256


def _validate_roles(roles: np.ndarray) -> np.ndarray:
    raw = np.asarray(roles)
    if not (raw.ndim == 2 and raw.shape[0] >= 1 and raw.shape[1] == 3 and np.issubdtype(raw.dtype, np.integer)):
        raise ValueError("Expected integer roles[N>=1, 3]")
    expected = np.array([0, 1, 2], dtype=raw.dtype)
    if not bool(np.all(np.sort(raw, axis=1) == expected)):
        raise ValueError("Each row of roles must be a permutation of (0, 1, 2)")
    return raw


def _expected_shape(key: str, n: int, n_rooms: int) -> tuple[int, ...]:
    if key in _APPROX_6D_KEYS:
        return (n, n_rooms, 6)
    if key in _INT_3D_KEYS or key in _APPROX_3D_KEYS:
        return (n, n_rooms, 3)
    return (n, n_rooms)


def _first_loc(mask: np.ndarray, start: int, n_rooms: int) -> tuple[int, int, int]:
    idx = int(np.flatnonzero(mask)[0])
    w, t = divmod(start + idx, n_rooms)
    return idx, w, t


def _slice_cur(
    arr: np.ndarray,
    total: int,
    start: int,
    stop: int,
    w_idx: np.ndarray | None,
    t_idx: np.ndarray,
) -> np.ndarray:
    if arr.flags.c_contiguous:
        return arr.reshape(total, *arr.shape[2:])[start:stop]
    assert w_idx is not None
    return arr[w_idx, t_idx]


def _slice_prev(
    arr: np.ndarray,
    total: int,
    start: int,
    stop: int,
    w_idx: np.ndarray | None,
    prev_t: np.ndarray | None,
    is_r0: np.ndarray,
    init_val: object,
    dtype: np.dtype | type,
) -> np.ndarray:
    m = stop - start
    tail = arr.shape[2:]
    out = np.empty((m, *tail), dtype=dtype)
    if arr.flags.c_contiguous:
        view = arr.reshape(total, *tail)
        if start > 0:
            out[:] = view[start - 1 : stop - 1]
        elif m > 1:
            out[1:] = view[: m - 1]
    else:
        assert w_idx is not None and prev_t is not None
        out[:] = arr[w_idx, prev_t]
    out[is_r0] = init_val
    return out


def _check_no_reconstructed_clip(
    st_prev: tuple[np.ndarray, ...],
    st_next: tuple[np.ndarray, ...],
    bonus: np.ndarray,
    start: int,
    n_rooms: int,
    step_label: str,
) -> None:
    if not bool(np.any(np.abs(st_next[3]) >= _CLIP)):
        return
    h_old = np.maximum(_ZERO, _ONE - st_prev[0] / _TEN)
    h_new = np.maximum(_ZERO, _ONE - st_next[0] / _TEN)
    mod = (h_old * h_old - h_new * h_new + bonus - st_prev[4]).astype(_F32)
    raw = (st_prev[3] + (_F32(1.5) * mod)[:, None] * st_next[5]).astype(_F32)
    clipped = np.any(np.abs(raw) > _CLIP, axis=1)
    if bool(np.any(clipped)):
        idx, w, t = _first_loc(clipped, start, n_rooms)
        raise AssertionError(
            f"world={w} room={t}: unexpected {step_label} weight clip "
            f"(max|raw|={float(np.max(np.abs(raw[idx]))):.9g})"
        )


def check_rules(
    roles: np.ndarray,
    marks: np.ndarray,
    labels: np.ndarray,
    noise: np.ndarray,
    mode: str,
    r: Mapping[str, np.ndarray],
    *,
    tol: float = 5e-5,
    chunk_size: int = 16384,
) -> float:
    """Audit experiment-16 single-room transitions from recorded previous state; return max abs float error."""
    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError(f"Unknown mode: {mode!r}. Expected one of {_MODES}.")
    if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, (int, float, np.integer, np.floating)):
        raise ValueError(f"tol must be finite and non-negative, got {tol!r}")
    tol_val = float(tol)
    if not math.isfinite(tol_val) or tol_val < 0.0:
        raise ValueError(f"tol must be finite and non-negative, got {tol!r}")
    if isinstance(chunk_size, (bool, np.bool_)) or not isinstance(chunk_size, (int, np.integer)) or int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    step_chunk = int(chunk_size)
    if not isinstance(r, Mapping):
        raise ValueError("Expected r to be a Mapping")

    roles_arr = _validate_roles(roles)
    n = roles_arr.shape[0]

    marks_raw = np.asarray(marks)
    if not (
        marks_raw.ndim == 2
        and marks_raw.shape[0] == n
        and 1 <= marks_raw.shape[1] <= _MAX_ROOMS
        and np.issubdtype(marks_raw.dtype, np.integer)
    ):
        raise ValueError(f"Expected integer marks[{n}, 1<=T<={_MAX_ROOMS}]")
    n_rooms = marks_raw.shape[1]

    labels_raw = np.asarray(labels)
    if labels_raw.shape != (n, n_rooms, 3) or not np.issubdtype(labels_raw.dtype, np.integer):
        raise ValueError(f"Expected integer labels[{n}, {n_rooms}, 3]")

    noise_raw = np.asarray(noise)
    is_real = np.issubdtype(noise_raw.dtype, np.floating) or np.issubdtype(noise_raw.dtype, np.integer)
    if noise_raw.shape != (n, n_rooms, 4) or not is_real:
        raise ValueError(f"Expected real noise[{n}, {n_rooms}, 4]")

    keys = set(r.keys())
    if keys != _ALL_KEYS:
        missing = sorted(_ALL_KEYS - keys)
        extra = sorted(keys - _ALL_KEYS)
        raise ValueError(f"Key mismatch in r: missing={missing}, extra={extra}")

    got: dict[str, np.ndarray] = {}
    for key in (*_INT_KEYS, *_BOOL_KEYS, *_FLOAT_KEYS):
        arr = np.asarray(r[key])
        exp_shape = _expected_shape(key, n, n_rooms)
        if arr.shape != exp_shape:
            raise ValueError(f"Unexpected shape for {key}: {arr.shape} != {exp_shape}")
        if key in _INT_KEYS and not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"Expected integer dtype for {key}, got {arr.dtype}")
        if key in _BOOL_KEYS and arr.dtype != np.bool_:
            raise ValueError(f"Expected bool dtype for {key}, got {arr.dtype}")
        if key in _FLOAT_KEYS and not np.issubdtype(arr.dtype, np.floating):
            raise ValueError(f"Expected floating dtype for {key}, got {arr.dtype}")
        got[key] = arr

    total = n * n_rooms
    need_2d_idx = not all(a.flags.c_contiguous for a in (marks_raw, labels_raw, noise_raw, *got.values()))

    for start in range(0, total, step_chunk):
        stop = min(start + step_chunk, total)
        flat = np.arange(start, stop, dtype=np.intp)
        t_idx = flat % n_rooms
        w_idx = (flat // n_rooms) if need_2d_idx else None
        mk = _slice_cur(marks_raw, total, start, stop, w_idx, t_idx)
        if not bool(np.all((mk == 1) | (mk == -1))):
            raise ValueError("marks must contain only values in {-1, +1}")
        lb = _slice_cur(labels_raw, total, start, stop, w_idx, t_idx)
        if not bool(np.all((lb >= -1) & (lb <= 1))):
            raise ValueError("labels must contain only values in {-1, 0, +1}")
        ns = _slice_cur(noise_raw, total, start, stop, w_idx, t_idx).astype(_F32, copy=False)
        if not bool(np.isfinite(ns).all()):
            raise ValueError("noise contains non-finite values")

    is_fixed = mode == "fixed"
    uses_bonus = mode in ("first", "sparse", "recent")
    init_food = _F32(float(_FOOD_PER_ROOM) * n_rooms)
    init_energy_64 = float(_FOOD_PER_ROOM) * n_rooms + 8.0
    max_err = 0.0

    for start in range(0, total, step_chunk):
        stop = min(start + step_chunk, total)
        m = stop - start
        rows = np.arange(m, dtype=np.intp)
        flat = np.arange(start, stop, dtype=np.intp)
        t_idx = flat % n_rooms
        is_r0 = t_idx == 0
        w_idx = (flat // n_rooms) if need_2d_idx else None
        prev_t = np.maximum(t_idx - 1, 0) if need_2d_idx else None

        cur = {k: _slice_cur(arr, total, start, stop, w_idx, t_idx) for k, arr in got.items()}
        for k in _FLOAT_KEYS:
            if not bool(np.isfinite(cur[k]).all()):
                bad = ~np.isfinite(cur[k])
                if bad.ndim > 1:
                    bad = np.any(bad, axis=tuple(range(1, bad.ndim)))
                _, w, t = _first_loc(bad, start, n_rooms)
                raise AssertionError(f"world={w} room={t}: non-finite output in {k}")
        if not bool(np.all(cur["finite"])):
            _, w, t = _first_loc(~cur["finite"], start, n_rooms)
            raise AssertionError(f"world={w} room={t}: finite flag is False")
        if not bool(np.all(cur["alive"])):
            _, w, t = _first_loc(~cur["alive"], start, n_rooms)
            raise AssertionError(f"world={w} room={t}: unexpected death (alive is False)")
        if not bool(np.all(cur["clips"] == 0)):
            idx, w, t = _first_loc(cur["clips"] != 0, start, n_rooms)
            raise AssertionError(f"world={w} room={t}: expected zero clips, got {int(cur['clips'][idx])}")

        marks_c = _slice_cur(marks_raw, total, start, stop, w_idx, t_idx).astype(np.int32, copy=False)
        labels_c = _slice_cur(labels_raw, total, start, stop, w_idx, t_idx).astype(np.int32, copy=False)
        noise_c = _slice_cur(noise_raw, total, start, stop, w_idx, t_idx).astype(_F32, copy=False)

        prev_body = _slice_prev(got["body"], total, start, stop, w_idx, prev_t, is_r0, _INIT_BODY, _F32)
        prev_reserve = _slice_prev(got["reserve"], total, start, stop, w_idx, prev_t, is_r0, _INIT_RESERVE, _F32)
        prev_alive = _slice_prev(got["alive"], total, start, stop, w_idx, prev_t, is_r0, True, np.bool_)
        prev_weights = _slice_prev(got["weights"], total, start, stop, w_idx, prev_t, is_r0, _ZERO, _F32)
        prev_base = _slice_prev(got["baseline"], total, start, stop, w_idx, prev_t, is_r0, _ZERO, _F32)
        prev_trace = _slice_prev(got["trace"], total, start, stop, w_idx, prev_t, is_r0, _ZERO, _F32)
        prev_theta = _slice_prev(got["theta"], total, start, stop, w_idx, prev_t, is_r0, _ZERO, _F32)
        prev_held = _slice_prev(got["held"], total, start, stop, w_idx, prev_t, is_r0, _ZERO, _F32)
        prev_visits = _slice_prev(got["visits"], total, start, stop, w_idx, prev_t, is_r0, np.int32(0), np.int32)
        prev_food = _slice_prev(got["food_total"], total, start, stop, w_idx, prev_t, is_r0, init_food, _F32)

        st0 = (prev_body, prev_reserve, prev_alive, prev_weights, prev_base, prev_trace)
        z1 = np.zeros(m, dtype=_F32)

        # Step 1: gate selection and empty passage step
        entered = prev_alive
        gate_logits = prev_weights[:, :3]
        probs = _softmax3(gate_logits)
        probs_exp = np.where(entered[:, None], probs, _ZERO)
        gate_scores = (gate_logits + noise_c[:, :3]).astype(_F32)
        g_idx = np.argmax(gate_scores, axis=1).astype(np.int32)
        gate_exp = np.where(entered, g_idx, np.int32(-1))
        if not np.array_equal(cur["gate"], gate_exp):
            idx, w, t = _first_loc(cur["gate"] != gate_exp, start, n_rooms)
            raise AssertionError(
                f"world={w} room={t}: gate mismatch got={int(cur['gate'][idx])} "
                f"exp={int(gate_exp[idx])} scores={gate_scores[idx].tolist()}"
            )

        onehot = np.zeros((m, 3), dtype=_F32)
        onehot[rows, g_idx] = _ONE
        score1 = np.zeros((m, 6), dtype=_F32)
        score1[:, :3] = np.where(entered[:, None], (onehot - probs).astype(_F32), _ZERO)
        st1, sp1 = _step(st0, entered, z1, score1, z1, is_fixed)
        if not is_fixed:
            _check_no_reconstructed_clip(st0, st1, z1, start, n_rooms, "step-1")

        # Step 2: side selection, equal-ecology eating, and experiment-16 validation/learning
        active = st1[2]
        x_f = marks_c.astype(_F32)
        w_g = st1[3][rows, g_idx + 3]
        logit = (w_g * x_f).astype(_F32)
        side_margin = (logit + noise_c[:, 3]).astype(_F32)
        right = side_margin > _ZERO
        side_exp = np.where(active, right.astype(np.int32), np.int32(-1))
        if not np.array_equal(cur["side"], side_exp):
            idx, w, t = _first_loc(cur["side"] != side_exp, start, n_rooms)
            margin_val = float(side_margin[idx])
            near = abs(margin_val) <= _SIDE_CONTEST_TOL
            kind = f"near-boundary side contest (|margin| <= {_SIDE_CONTEST_TOL:g})" if near else "side mismatch"
            raise AssertionError(
                f"world={w} room={t}: {kind}: got={int(cur['side'][idx])} exp={int(side_exp[idx])} "
                f"logit={float(logit[idx]):.9g} noise={float(noise_c[idx, 3]):.9g} margin={margin_val:.9g}"
            )

        p_right = _sigmoid(logit)
        score2 = np.zeros((m, 6), dtype=_F32)
        score2[rows, g_idx + 3] = np.where(
            active, ((right.astype(_F32) - p_right) * x_f).astype(_F32), _ZERO
        )

        y_raw = labels_c[rows, g_idx]
        seen_exp = np.where(active, y_raw, np.int32(0))
        eaten_exp = np.where(active, _INTAKE, _ZERO)
        food_exp = (prev_food - eaten_exp).astype(_F32)

        k_prev = prev_visits[rows, g_idx]
        first_ever = k_prev == 0
        is_val = first_ever if mode == "first" else ((k_prev & 1) == 0)
        val_event = active & is_val
        train_event = active & ~is_val

        xy = (marks_c * y_raw).astype(_F32)
        old_theta = prev_theta[rows, g_idx]
        old_held = prev_held[rows, g_idx]
        err_raw = (xy - old_theta).astype(_F32)
        error_exp = np.where(active, (err_raw * err_raw).astype(_F32), _ZERO)

        vis_old = prev_visits > 0
        sq_old = (prev_held - prev_theta).astype(_F32)
        sq_old = (sq_old * sq_old).astype(_F32)
        n_vis_old = np.maximum(1, np.sum(vis_old, axis=1)).astype(_F32)
        old_loss = (np.sum(np.where(vis_old, sq_old, _ZERO), axis=1) / n_vis_old).astype(_F32)

        theta_cand = (old_theta + _F32(0.25) * err_raw).astype(_F32)
        new_theta_g = np.where(train_event, theta_cand, old_theta)
        d_old = (old_held - old_theta).astype(_F32)
        d_new = (old_held - new_theta_g).astype(_F32)
        prog_raw = ((d_old * d_old - d_new * d_new) / n_vis_old).astype(_F32)
        progress_exp = np.where(train_event, prog_raw, _ZERO)

        store_held = val_event & (first_ever if mode == "sparse" else True)
        new_held_g = np.where(store_held, xy, old_held)

        new_theta = prev_theta.copy()
        new_theta[rows, g_idx] = new_theta_g
        new_held = prev_held.copy()
        new_held[rows, g_idx] = new_held_g
        new_visits = prev_visits.copy()
        new_visits[rows, g_idx] = np.where(active, k_prev + np.int32(1), k_prev)

        vis_new = new_visits > 0
        sq_new = (new_held - new_theta).astype(_F32)
        sq_new = (sq_new * sq_new).astype(_F32)
        n_vis_new = np.maximum(1, np.sum(vis_new, axis=1)).astype(_F32)
        loss_exp = (np.sum(np.where(vis_new, sq_new, _ZERO), axis=1) / n_vis_new).astype(_F32)
        change_exp = np.where(val_event, (loss_exp - old_loss).astype(_F32), _ZERO)

        bonus = (_F32(0.5) * progress_exp).astype(_F32) if uses_bonus else z1
        st2, sp2 = _step(st1, active, eaten_exp, score2, bonus, is_fixed)
        if not is_fixed:
            _check_no_reconstructed_clip(st1, st2, bonus, start, n_rooms, "step-2")
        body_exp, reserve_exp, alive_exp, w_exp, base_exp, trace_exp = st2
        spent_exp = (sp1 + sp2).astype(_F32)

        # Exact discrete and physical verification
        for key, exp in (
            ("seen", seen_exp),
            ("visits", new_visits),
            ("alive", alive_exp),
            ("body", body_exp),
            ("reserve", reserve_exp),
            ("eaten", eaten_exp),
            ("spent", spent_exp),
            ("food_total", food_exp),
        ):
            if not np.array_equal(cur[key], exp):
                bad = cur[key] != exp
                if bad.ndim > 1:
                    bad = np.any(bad, axis=tuple(range(1, bad.ndim)))
                _, w, t = _first_loc(bad, start, n_rooms)
                raise AssertionError(f"world={w} room={t}: {key} mismatch")

        rooms_done = (t_idx + 1).astype(np.float64)
        abs_food_exp = (init_food - _INTAKE * (t_idx + 1).astype(_F32)).astype(_F32)
        if not np.array_equal(cur["food_total"], abs_food_exp):
            _, w, t = _first_loc(cur["food_total"] != abs_food_exp, start, n_rooms)
            raise AssertionError(f"world={w} room={t}: food_total accounting mismatch")
        b64 = cur["body"].astype(np.float64)
        s64 = cur["reserve"].astype(np.float64)
        f64 = cur["food_total"].astype(np.float64)
        if not bool(np.all((b64 == 6.0) & (s64 == 2.0))):
            _, w, t = _first_loc((b64 != 6.0) | (s64 != 2.0), start, n_rooms)
            raise AssertionError(f"world={w} room={t}: equal-ecology body/reserve invariant violated")
        if not bool(np.all(f64 + b64 + s64 + 1.125 * rooms_done == init_energy_64)):
            _, w, t = _first_loc(f64 + b64 + s64 + 1.125 * rooms_done != init_energy_64, start, n_rooms)
            raise AssertionError(f"world={w} room={t}: world energy conservation violated")

        if bool(np.any(val_event)) and not bool(np.all(cur["progress"][val_event] == _ZERO)):
            _, w, t = _first_loc(val_event & (cur["progress"] != _ZERO), start, n_rooms)
            raise AssertionError(f"world={w} room={t}: validation event progress nonzero")
        non_val = ~val_event
        if bool(np.any(non_val)) and not bool(np.all(cur["change"][non_val] == _ZERO)):
            _, w, t = _first_loc(non_val & (cur["change"] != _ZERO), start, n_rooms)
            raise AssertionError(f"world={w} room={t}: non-validation event change nonzero")
        unvisited = new_visits == 0
        if bool(np.any(unvisited)):
            if not bool(np.all(cur["held"][unvisited] == _ZERO)):
                _, w, t = _first_loc(np.any(unvisited & (cur["held"] != _ZERO), axis=1), start, n_rooms)
                raise AssertionError(f"world={w} room={t}: unvisited held nonzero")
            if not bool(np.all(cur["theta"][unvisited] == _ZERO)):
                _, w, t = _first_loc(np.any(unvisited & (cur["theta"] != _ZERO), axis=1), start, n_rooms)
                raise AssertionError(f"world={w} room={t}: unvisited theta nonzero")
        if is_fixed and not bool(np.all(cur["weights"] == _ZERO)):
            _, w, t = _first_loc(np.any(cur["weights"] != _ZERO, axis=1), start, n_rooms)
            raise AssertionError(f"world={w} room={t}: fixed weights mutated")

        # Simulated float error checks
        for key, exp in (
            ("probs", probs_exp),
            ("trace", trace_exp),
            ("weights", w_exp),
            ("baseline", base_exp),
            ("theta", new_theta),
            ("held", new_held),
            ("loss", loss_exp),
            ("change", change_exp),
            ("error", error_exp),
            ("progress", progress_exp),
        ):
            if not bool(np.isfinite(exp).all()):
                raise AssertionError(f"reconstructed {key} contains non-finite values")
            diff = np.abs(cur[key].astype(np.float64) - exp.astype(np.float64))
            err = float(np.max(diff))
            if err > tol_val:
                bad = diff > tol_val
                if bad.ndim > 1:
                    bad = np.any(bad, axis=tuple(range(1, bad.ndim)))
                _, w, t = _first_loc(bad, start, n_rooms)
                raise AssertionError(f"world={w} room={t}: {key} max err={err:.9g} > {tol_val}")
            if err > max_err:
                max_err = err

    return float(max_err)
