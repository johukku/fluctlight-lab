"""Independent pure-NumPy vectorized transition auditor for experiments 17 and 18."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from fluctlight.zone_reference import _sigmoid, _softmax3, _step

_MODES = ("adapt", "stop", "save_on", "save_off", "old_on", "old_off", "train_on", "train_off")
_OLD_MODES = frozenset(("old_on", "old_off"))
_SCHED_MODES = frozenset(("save_on", "save_off", "old_on", "old_off", "train_on", "train_off"))
_INT_KEYS = ("gate", "side", "seen", "clips", "visits")
_BOOL_KEYS = ("alive", "finite")
_EXACT_FLOAT_KEYS = ("body", "reserve", "eaten", "spent", "food_total", "held")
_APPROX_KEYS = ("probs", "theta", "trace", "weights", "baseline", "loss", "change", "error", "progress")
_FLOAT_KEYS = _EXACT_FLOAT_KEYS + _APPROX_KEYS
_ALL_KEYS = frozenset((*_INT_KEYS, *_BOOL_KEYS, *_FLOAT_KEYS))
_OLD_ALL_KEYS = _ALL_KEYS | frozenset(("scored",))
_KEYS_3 = frozenset(("visits", "theta", "held", "probs"))
_KEYS_6 = frozenset(("weights", "trace"))

_F32 = np.float32
_ZERO, _ONE, _TEN, _CLIP = _F32(0.0), _F32(1.0), _F32(10.0), _F32(16.0)
_INIT_BODY, _INIT_RESERVE, _ROOM_SPENT, _FOOD_PER_ROOM = _F32(6.0), _F32(2.0), _F32(1.125), _F32(6.75)
_MEAL_SUM, _MEAL_TOL, _SWITCH, _MAX_ROOMS = 3.375, 1e-5, 128, 256


def _first_world(bad: np.ndarray) -> int:
    if bad.ndim > 1:
        bad = np.any(bad, axis=tuple(range(1, bad.ndim)))
    return int(np.flatnonzero(bad)[0])


def _check_exact(cur: np.ndarray, exp: np.ndarray, key: str, t: int) -> None:
    if not np.array_equal(cur, exp):
        w = _first_world(cur != exp)
        raise AssertionError(f"world={w} room={t}: {key} mismatch got={cur[w].tolist()} exp={exp[w].tolist()}")


def _loss_and_nvis(visits: np.ndarray, held: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vis = visits > 0
    d = (held - theta).astype(_F32)
    n_vis = np.maximum(1, np.sum(vis, axis=1)).astype(_F32)
    return (np.sum(np.where(vis, (d * d).astype(_F32), _ZERO), axis=1) / n_vis).astype(_F32), n_vis


def _check_no_clip(
    st_prev: tuple[np.ndarray, ...], st_next: tuple[np.ndarray, ...], bonus: np.ndarray, t: int, label: str
) -> None:
    if not bool(np.any(np.abs(st_next[3]) >= _CLIP)):
        return
    h_old = np.maximum(_ZERO, _ONE - st_prev[0] / _TEN)
    h_new = np.maximum(_ZERO, _ONE - st_next[0] / _TEN)
    mod = (h_old * h_old - h_new * h_new + bonus - st_prev[4]).astype(_F32)
    raw = (st_prev[3] + (_F32(1.5) * mod)[:, None] * st_next[5]).astype(_F32)
    clipped = np.any(np.abs(raw) > _CLIP, axis=1)
    if bool(np.any(clipped)):
        w = _first_world(clipped)
        raise AssertionError(f"world={w} room={t}: unexpected {label} clip (max|raw|={float(np.max(np.abs(raw[w]))):.9g})")


def _is_real(arr: np.ndarray) -> bool:
    return np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)


def check_adaptation(
    roles: np.ndarray,
    marks: np.ndarray,
    labels: np.ndarray,
    noise: np.ndarray,
    meals: np.ndarray,
    mode: str,
    r: Mapping[str, np.ndarray],
) -> float:
    """Audit experiment-17/18 single-room transitions from recorded previous state; return max abs float error."""
    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError(f"Unknown mode: {mode!r}. Expected one of {_MODES}.")
    is_old = mode in _OLD_MODES
    exp_keys = _OLD_ALL_KEYS if is_old else _ALL_KEYS
    if not isinstance(r, Mapping) or set(r.keys()) != exp_keys:
        got_keys = set(r.keys()) if isinstance(r, Mapping) else set()
        raise ValueError(f"Invalid r keys: missing={sorted(exp_keys - got_keys)}, extra={sorted(got_keys - exp_keys)}")

    roles_arr = np.asarray(roles)
    if not (
        roles_arr.ndim == 2 and roles_arr.shape[0] >= 1 and roles_arr.shape[1] == 3
        and np.issubdtype(roles_arr.dtype, np.integer)
        and bool(np.all(np.sort(roles_arr, axis=1) == np.array([0, 1, 2], dtype=roles_arr.dtype)))
    ):
        raise ValueError("Expected integer roles[N>=1, 3] with rows as permutations of (0, 1, 2)")
    n = roles_arr.shape[0]

    marks_raw, labels_raw = np.asarray(marks), np.asarray(labels)
    noise_raw, meals_raw = np.asarray(noise), np.asarray(meals)
    if not (marks_raw.ndim == 2 and marks_raw.shape[0] == n and 1 <= marks_raw.shape[1] <= _MAX_ROOMS and np.issubdtype(marks_raw.dtype, np.integer)):
        raise ValueError(f"Expected integer marks[{n}, 1<=T<={_MAX_ROOMS}]")
    n_rooms = marks_raw.shape[1]
    if labels_raw.shape != (n, n_rooms, 3) or not np.issubdtype(labels_raw.dtype, np.integer):
        raise ValueError(f"Expected integer labels[{n}, {n_rooms}, 3]")
    if noise_raw.shape != (n, n_rooms, 4) or not _is_real(noise_raw):
        raise ValueError(f"Expected real noise[{n}, {n_rooms}, 4]")
    if meals_raw.shape != (n, n_rooms, 3) or not _is_real(meals_raw):
        raise ValueError(f"Expected real meals[{n}, {n_rooms}, 3]")

    float_keys = _FLOAT_KEYS + (("scored",) if is_old else ())
    got: dict[str, np.ndarray] = {}
    for key in (*_INT_KEYS, *_BOOL_KEYS, *float_keys):
        arr = np.asarray(r[key])
        exp_shape = (n, n_rooms, 6) if key in _KEYS_6 else ((n, n_rooms, 3) if key in _KEYS_3 else (n, n_rooms))
        if arr.shape != exp_shape:
            raise ValueError(f"Unexpected shape for {key}: {arr.shape} != {exp_shape}")
        if (key in _INT_KEYS and not np.issubdtype(arr.dtype, np.integer)) or (
            key in _BOOL_KEYS and arr.dtype != np.bool_
        ) or (key in float_keys and not np.issubdtype(arr.dtype, np.floating)):
            raise ValueError(f"Unexpected dtype for {key}: {arr.dtype}")
        got[key] = arr

    for t in range(n_rooms):
        mk, lb = marks_raw[:, t], labels_raw[:, t]
        if not bool(np.all((mk == 1) | (mk == -1))) or not bool(np.all((lb >= -1) & (lb <= 1))):
            raise ValueError(f"room={t}: marks must be in {{-1,+1}} and labels in {{-1,0,+1}}")
        ns, ml = noise_raw[:, t].astype(_F32, copy=False), meals_raw[:, t].astype(_F32, copy=False)
        if not bool(np.isfinite(ns).all()) or not bool(np.isfinite(ml).all()) or not bool(np.all(ml >= _ZERO)):
            raise ValueError(f"room={t}: non-finite noise/meals or negative meals")
        if not bool(np.all(np.abs(np.sum(ml.astype(np.float64), axis=1) - _MEAL_SUM) <= _MEAL_TOL)):
            raise ValueError(f"room={t}: meals must sum to {_MEAL_SUM} per room")

    rows = np.arange(n, dtype=np.intp)
    z1, z3, z6 = np.zeros(n, dtype=_F32), np.zeros((n, 3), dtype=_F32), np.zeros((n, 6), dtype=_F32)
    init_st = (np.full(n, _INIT_BODY, dtype=_F32), np.full(n, _INIT_RESERVE, dtype=_F32), np.ones(n, dtype=np.bool_), z6, z1, z6)
    init_visits, init_food = np.zeros((n, 3), dtype=np.int32), np.full(n, _F32(float(_FOOD_PER_ROOM) * n_rooms), dtype=_F32)
    visits_127 = got["visits"][:, _SWITCH - 1].astype(np.int32, copy=False) if n_rooms > _SWITCH else None
    held_127 = got["held"][:, _SWITCH - 1].astype(_F32, copy=False) if n_rooms > _SWITCH else None
    is_sched, is_train, max_err = mode in _SCHED_MODES, mode in ("train_on", "train_off"), 0.0

    for t in range(n_rooms):
        cur = {k: arr[:, t] for k, arr in got.items()}
        for k in float_keys:
            if not bool(np.isfinite(cur[k]).all()):
                raise AssertionError(f"world={_first_world(~np.isfinite(cur[k]))} room={t}: non-finite output in {k}")
        if not bool(np.all(cur["finite"])):
            raise AssertionError(f"world={_first_world(~cur['finite'])} room={t}: finite flag is False")
        if not bool(np.all(cur["alive"])):
            raise AssertionError(f"world={_first_world(~cur['alive'])} room={t}: unexpected death")
        if not bool(np.all(cur["clips"] == 0)):
            w = _first_world(cur["clips"] != 0)
            raise AssertionError(f"world={w} room={t}: expected zero clips, got {int(cur['clips'][w])}")

        if t == 0:
            st0, prev_theta, prev_held, prev_visits, prev_food = init_st, z3, z3, init_visits, init_food
        else:
            pm = t - 1
            st0 = (
                got["body"][:, pm].astype(_F32, copy=False), got["reserve"][:, pm].astype(_F32, copy=False),
                got["alive"][:, pm], got["weights"][:, pm].astype(_F32, copy=False),
                got["baseline"][:, pm].astype(_F32, copy=False), got["trace"][:, pm].astype(_F32, copy=False),
            )
            prev_theta = got["theta"][:, pm].astype(_F32, copy=False)
            prev_held = got["held"][:, pm].astype(_F32, copy=False)
            prev_visits = got["visits"][:, pm].astype(np.int32, copy=False)
            prev_food = got["food_total"][:, pm].astype(_F32, copy=False)

        marks_t, labels_t = marks_raw[:, t].astype(np.int32, copy=False), labels_raw[:, t].astype(np.int32, copy=False)
        noise_t, meals_t = noise_raw[:, t].astype(_F32, copy=False), meals_raw[:, t].astype(_F32, copy=False)
        is_fixed = (mode == "stop") and (t >= _SWITCH)
        use_bonus = is_sched and (t < _SWITCH or mode.endswith("_on"))

        # Step 1: gate selection and empty passage
        entered, gate_logits = st0[2], st0[3][:, :3]
        probs = _softmax3(gate_logits)
        probs_exp = np.where(entered[:, None], probs, _ZERO)
        gate_scores = (gate_logits + noise_t[:, :3]).astype(_F32)
        g_idx = np.argmax(gate_scores, axis=1).astype(np.int32)
        gate_exp = np.where(entered, g_idx, np.int32(-1))
        if not np.array_equal(cur["gate"], gate_exp):
            w = _first_world(cur["gate"] != gate_exp)
            raise AssertionError(f"world={w} room={t}: gate mismatch got={int(cur['gate'][w])} exp={int(gate_exp[w])} scores={gate_scores[w].tolist()}")
        onehot = np.zeros((n, 3), dtype=_F32)
        onehot[rows, g_idx] = _ONE
        score1 = np.zeros((n, 6), dtype=_F32)
        score1[:, :3] = np.where(entered[:, None], (onehot - probs).astype(_F32), _ZERO)
        st1, sp1 = _step(st0, entered, z1, score1, z1, is_fixed)
        if not is_fixed:
            _check_no_clip(st0, st1, z1, t, "step-1")

        # Step 2: side selection, per-gate meal intake, and predictor update
        active = st1[2]
        if not bool(np.all(active)):
            raise AssertionError(f"world={_first_world(~active)} room={t}: unexpected step-1 death")
        x_f = marks_t.astype(_F32)
        logit = (st1[3][rows, g_idx + 3] * x_f).astype(_F32)
        side_margin = (logit + noise_t[:, 3]).astype(_F32)
        right = side_margin > _ZERO
        side_exp = np.where(active, right.astype(np.int32), np.int32(-1))
        if not np.array_equal(cur["side"], side_exp):
            w = _first_world(cur["side"] != side_exp)
            raise AssertionError(f"world={w} room={t}: side mismatch got={int(cur['side'][w])} exp={int(side_exp[w])} logit={float(logit[w]):.9g} noise={float(noise_t[w, 3]):.9g} margin={float(side_margin[w]):.9g}")
        score2 = np.zeros((n, 6), dtype=_F32)
        score2[rows, g_idx + 3] = np.where(active, ((right.astype(_F32) - _sigmoid(logit)) * x_f).astype(_F32), _ZERO)

        y_raw = labels_t[rows, g_idx]
        seen_exp = np.where(active, y_raw, np.int32(0))
        eaten_exp = np.where(active, meals_t[rows, g_idx], _ZERO)
        food_exp = (prev_food - eaten_exp).astype(_F32)

        k_prev = prev_visits[rows, g_idx]
        is_val = (k_prev & 1) == 0
        use_old_held = np.zeros(n, dtype=np.bool_)
        if is_sched and t >= _SWITCH:
            assert visits_127 is not None
            k_start = visits_127[rows, g_idx]
            q = k_prev - k_start
            is_k = roles_arr[rows, g_idx] == 0
            forced_val = np.where(k_start > 0, (q & 1) == 1, (q & 1) == 0) if is_train else ((q & 1) == 0)
            is_val = np.where(is_k, forced_val, is_val)
            if is_old:
                use_old_held = active & ~is_val & is_k & (k_start > 0) & (q == 1)
        val_event, train_event = active & is_val, active & ~is_val

        xy = (marks_t * y_raw).astype(_F32)
        old_theta, old_held = prev_theta[rows, g_idx], prev_held[rows, g_idx]
        err_raw = (xy - old_theta).astype(_F32)
        error_exp = np.where(active, (err_raw * err_raw).astype(_F32), _ZERO)
        old_loss, n_vis_old = _loss_and_nvis(prev_visits, prev_held, prev_theta)

        new_theta_g = np.where(train_event, (old_theta + _F32(0.25) * err_raw).astype(_F32), old_theta)
        d_old, d_new = (old_held - old_theta).astype(_F32), (old_held - new_theta_g).astype(_F32)
        progress_exp = np.where(train_event, ((d_old * d_old - d_new * d_new) / n_vis_old).astype(_F32), _ZERO)
        scored_exp = progress_exp
        if is_old and t >= _SWITCH:
            assert held_127 is not None
            v_old = held_127[rows, g_idx]
            do_old, do_new = (v_old - old_theta).astype(_F32), (v_old - new_theta_g).astype(_F32)
            old_gain = ((do_old * do_old - do_new * do_new) / n_vis_old).astype(_F32)
            scored_exp = np.where(use_old_held, old_gain, progress_exp)

        new_theta, new_held, new_visits = prev_theta.copy(), prev_held.copy(), prev_visits.copy()
        new_theta[rows, g_idx] = new_theta_g
        new_held[rows, g_idx] = np.where(val_event, xy, old_held)
        new_visits[rows, g_idx] = np.where(active, k_prev + np.int32(1), k_prev)

        loss_exp, _ = _loss_and_nvis(new_visits, new_held, new_theta)
        change_exp = np.where(val_event, (loss_exp - old_loss).astype(_F32), _ZERO)

        bonus = (_F32(0.5) * scored_exp).astype(_F32) if use_bonus else z1
        st2, sp2 = _step(st1, active, eaten_exp, score2, bonus, is_fixed)
        if not is_fixed:
            _check_no_clip(st1, st2, bonus, t, "step-2")
        body_exp, reserve_exp, alive_exp, w_exp, base_exp, trace_exp = st2
        spent_exp = (sp1 + sp2).astype(_F32)

        for key, exp in (
            ("seen", seen_exp), ("visits", new_visits), ("held", new_held), ("alive", alive_exp),
            ("body", body_exp), ("reserve", reserve_exp), ("eaten", eaten_exp), ("spent", spent_exp), ("food_total", food_exp),
        ):
            _check_exact(cur[key], exp, key, t)
        if not bool(np.all(cur["spent"] == _ROOM_SPENT)):
            w = _first_world(cur["spent"] != _ROOM_SPENT)
            raise AssertionError(f"world={w} room={t}: spent={float(cur['spent'][w]):.9g} != {_ROOM_SPENT}")

        approx_checks = (
            ("probs", probs_exp), ("theta", new_theta), ("trace", trace_exp), ("weights", w_exp), ("baseline", base_exp),
            ("loss", loss_exp), ("change", change_exp), ("error", error_exp), ("progress", progress_exp),
        )
        if is_old:
            approx_checks = (*approx_checks, ("scored", scored_exp))
        for key, exp in approx_checks:
            if not bool(np.isfinite(exp).all()):
                raise AssertionError(f"world={_first_world(~np.isfinite(exp))} room={t}: non-finite reconstructed {key}")
            max_err = max(max_err, float(np.max(np.abs(cur[key].astype(np.float64) - exp.astype(np.float64)))))

    return float(max_err)
