"""Independent pure-NumPy reference checker for experiment 11 (vectorized and single-world)."""
from __future__ import annotations

from collections.abc import Mapping
import math
import numpy as np

_BASE_WEIGHTS = (1.5, 2.5, -3.0, 0.0, 0.0, 0.0)
_DY = np.array([-1, 0, 1, 0, 0], dtype=np.int32)
_DX = np.array([0, 1, 0, -1, 0], dtype=np.int32)
_REQUIRED_KEYS = (
    "y",
    "x",
    "alive",
    "body",
    "reserve",
    "food_total",
    "action",
    "eaten",
    "spent",
    "reward",
    "baseline",
    "modulator",
    "trace_max",
    "delta_max",
    "clipped",
    "finite",
    "seen_here",
    "p_eat",
    "weights",
)


def _is_bool_like(value: object) -> bool:
    return isinstance(value, (bool, np.bool_))


def _validate_gain_and_clip(gain: float, learn: bool, weight_clip: float | None) -> tuple[float, bool, float | None]:
    if _is_bool_like(gain):
        raise ValueError("gain must be a finite positive real number")
    g_val = float(gain)
    if not math.isfinite(g_val) or g_val <= 0.0:
        raise ValueError(f"gain must be finite and positive, got {gain!r}")
    if not _is_bool_like(learn):
        raise ValueError(f"learn must be a boolean, got {learn!r}")
    if weight_clip is None:
        clip_val = None
    else:
        if _is_bool_like(weight_clip):
            raise ValueError("weight_clip must be None or a finite positive real number")
        clip_val = float(weight_clip)
        if not math.isfinite(clip_val) or clip_val <= 0.0:
            raise ValueError(f"weight_clip must be finite and positive, got {weight_clip!r}")
    return g_val, bool(learn), clip_val


def check_numpy_gain_batch(
    foods: np.ndarray,
    noises: np.ndarray,
    res: Mapping[str, np.ndarray],
    *,
    gain: float,
    learn: bool,
    weight_clip: float | None = 16.0,
    tol: float = 5e-5,
) -> float:
    """Independently rebuild N trajectories in pure NumPy (vectorized over N) and verify every step."""
    if not __debug__:
        raise RuntimeError("NumPy cross-check requires Python assertions")

    g_val, is_learn, clip_val = _validate_gain_and_clip(gain, learn, weight_clip)
    f32 = np.float32
    zero = f32(0.0)
    one = f32(1.0)
    cost = f32(0.5625)

    grid = np.array(foods, dtype=f32, copy=True)
    noise_arr = np.asarray(noises, dtype=f32)
    if grid.ndim != 3 or grid.shape[1:] != (16, 16) or not np.isfinite(grid).all():
        raise ValueError("Expected finite foods[N, 16, 16]")
    if np.any(grid < zero):
        raise ValueError("foods must be non-negative")
    n_worlds, height, width = grid.shape
    if (
        noise_arr.ndim != 3
        or noise_arr.shape[0] != n_worlds
        or noise_arr.shape[1] < 1
        or noise_arr.shape[2] != 5
        or not np.isfinite(noise_arr).all()
    ):
        raise ValueError(f"Expected finite noises[{n_worlds}, T>=1, 5]")
    steps = int(noise_arr.shape[1])

    for key in _REQUIRED_KEYS:
        assert key in res, f"missing required key {key!r}"
    for key, val in res.items():
        arr = np.asarray(val)
        assert np.isfinite(arr).all(), f"non-finite output in {key}"
    assert bool(np.all(np.asarray(res["finite"], dtype=bool))), "res['finite'] contains False"

    has_raw = "raw_weights" in res
    for key in _REQUIRED_KEYS:
        expected_shape = (n_worlds, steps, 6) if key == "weights" else (n_worlds, steps)
        assert np.asarray(res[key]).shape == expected_shape, (
            f"unexpected shape for {key}: {np.asarray(res[key]).shape} != {expected_shape}"
        )
    if has_raw:
        assert np.asarray(res["raw_weights"]).shape == (n_worlds, steps, 6), "unexpected raw_weights shape"

    base_w = np.array(_BASE_WEIGHTS, dtype=f32)
    w_init = base_w if g_val == 1.0 else (base_w * f32(g_val)).astype(f32)
    w = np.broadcast_to(w_init, (n_worlds, 6)).copy()
    baseline = np.zeros(n_worlds, dtype=f32)
    trace = np.zeros((n_worlds, 6), dtype=f32)
    y = np.full(n_worlds, 8, dtype=np.int32)
    x = np.full(n_worlds, 8, dtype=np.int32)
    body = np.full(n_worlds, f32(6.0), dtype=f32)
    reserve = np.full(n_worlds, f32(2.0), dtype=f32)
    alive = np.ones(n_worlds, dtype=bool)
    eaten_mask = np.zeros((n_worlds, height, width), dtype=bool)

    frozen_w = np.empty((n_worlds, 6), dtype=f32)
    frozen_baseline = np.empty(n_worlds, dtype=f32)
    init_energy = grid.astype(np.float64).sum(axis=(1, 2)) + 8.0
    cum_spent = np.zeros(n_worlds, dtype=np.float64)
    max_err = 0.0

    got_action = np.asarray(res["action"])
    got_alive = np.asarray(res["alive"], dtype=bool)
    got_body = np.asarray(res["body"], dtype=f32)
    got_reserve = np.asarray(res["reserve"], dtype=f32)
    got_y = np.asarray(res["y"])
    got_x = np.asarray(res["x"])
    got_eaten = np.asarray(res["eaten"], dtype=f32)
    got_spent = np.asarray(res["spent"], dtype=f32)
    got_food_total = np.asarray(res["food_total"], dtype=np.float64)
    got_seen_here = np.asarray(res["seen_here"], dtype=bool)
    got_p_eat = np.asarray(res["p_eat"], dtype=f32)
    got_reward = np.asarray(res["reward"], dtype=f32)
    got_mod = np.asarray(res["modulator"], dtype=f32)
    got_base = np.asarray(res["baseline"], dtype=f32)
    got_trace_max = np.asarray(res["trace_max"], dtype=f32)
    got_delta_max = np.asarray(res["delta_max"], dtype=f32)
    got_clipped = np.asarray(res["clipped"], dtype=np.int64)
    got_weights = np.asarray(res["weights"], dtype=f32)
    got_raw = np.asarray(res["raw_weights"], dtype=f32) if has_raw else None

    for t in range(steps):
        alive_before = alive.copy()
        dead = np.flatnonzero(~alive_before)
        if dead.size > 0:
            assert np.all(got_action[dead, t] == -1), f"t={t}: dead action"
            assert not np.any(got_alive[dead, t]), f"t={t}: dead alive"
            assert np.all(got_eaten[dead, t] == zero), f"t={t}: dead eaten"
            assert np.all(got_spent[dead, t] == zero), f"t={t}: dead spent"
            assert np.all(got_reward[dead, t] == zero), f"t={t}: dead reward"
            assert np.all(got_mod[dead, t] == zero), f"t={t}: dead modulator"
            assert np.all(got_clipped[dead, t] == 0), f"t={t}: dead clipped"
            assert np.all(got_trace_max[dead, t] == zero), f"t={t}: dead trace_max"
            assert np.all(got_delta_max[dead, t] == zero), f"t={t}: dead delta_max"
            assert np.all(got_body[dead, t] == zero) and np.all(got_reserve[dead, t] == zero), (
                f"t={t}: dead energy"
            )
            assert np.all(got_y[dead, t] == y[dead]) and np.all(got_x[dead, t] == x[dead]), (
                f"t={t}: dead position moved"
            )
            assert np.array_equal(got_weights[dead, t], frozen_w[dead]), f"t={t}: weights not frozen"
            if got_raw is not None:
                assert np.array_equal(got_raw[dead, t], frozen_w[dead]), f"t={t}: raw_weights not frozen"
            assert np.array_equal(got_base[dead, t], frozen_baseline[dead]), f"t={t}: baseline not frozen"

        live = np.flatnonzero(alive_before)
        if live.size > 0:
            n_live = int(live.size)
            yl = y[live]
            xl = x[live]
            bl = body[live]
            sl = reserve[live]
            wl = w[live]
            basel = baseline[live]
            tracel = trace[live]

            here_food = grid[live, yl, xl]
            occupied = here_food > zero
            h = np.maximum(zero, one - bl / f32(10.0))
            s = np.minimum(one, np.maximum(zero, sl / f32(10.0)))

            X = np.zeros((n_live, 5, 6), dtype=f32)
            for a in range(4):
                ny = yl + _DY[a]
                nx = xl + _DX[a]
                in_b = (ny >= 0) & (ny < height) & (nx >= 0) & (nx < width)
                ny_c = np.clip(ny, 0, height - 1)
                nx_c = np.clip(nx, 0, width - 1)
                m = np.where(in_b, grid[live, ny_c, nx_c] / f32(3.0), zero)
                X[:, a, 0] = m
                X[:, a, 2] = np.where(in_b, zero, one)
                X[:, a, 4] = h * m
                X[:, a, 5] = s * m
            c = here_food / f32(3.0)
            X[:, 4, 1] = c
            X[:, 4, 3] = one
            X[:, 4, 4] = h * c
            X[:, 4, 5] = s * c

            logits = np.einsum("laj,lj->la", X, wl, dtype=f32)
            exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True)).astype(f32)
            probs = (exp_l / np.sum(exp_l, axis=1, keepdims=True)).astype(f32)
            p_eat = probs[:, 4]
            act = np.argmax(logits + noise_arr[live, t], axis=1).astype(np.int32)

            move = act < 4
            cand_y = yl + _DY[act]
            cand_x = xl + _DX[act]
            in_b_act = (cand_y >= 0) & (cand_y < height) & (cand_x >= 0) & (cand_x < width)
            y_new = np.where(move & in_b_act, cand_y, yl)
            x_new = np.where(move & in_b_act, cand_x, xl)

            eat = act == 4
            depleted = eaten_mask[live, y_new, x_new]
            assert not np.any(depleted & (got_eaten[live, t] > zero)), f"t={t}: duplicate eating on depleted cell"
            eaten = np.where(eat, grid[live, y_new, x_new], zero)
            if np.any(eat):
                eat_idx = live[eat]
                ey = y_new[eat]
                ex = x_new[eat]
                grid[eat_idx, ey, ex] = zero
                ate_pos = eaten[eat] > zero
                if np.any(ate_pos):
                    eaten_mask[eat_idx[ate_pos], ey[ate_pos], ex[ate_pos]] = True

            to_body = np.minimum(eaten, np.maximum(f32(10.0) - bl, zero))
            to_res = eaten - to_body
            b_eat = bl + to_body
            s_eat = sl + to_res

            total = b_eat + s_eat
            spent = np.minimum(total, cost)
            after = b_eat - spent
            transfer = np.minimum(s_eat, np.maximum(one - after, zero))
            died_now = total <= cost
            b_new = np.where(died_now, zero, after + transfer)
            s_new = np.where(died_now, zero, s_eat - transfer)
            alive_new = ~died_now

            next_h = np.maximum(zero, one - b_new / f32(10.0))
            reward = h * h - next_h * next_h
            mod = reward - basel
            base_new = basel + f32(0.1) * mod

            onehot = np.zeros((n_live, 5), dtype=f32)
            onehot[np.arange(n_live), act] = one
            score = np.einsum("laj,la->lj", X, onehot - probs, dtype=f32)
            trace_new = f32(0.8) * tracel + score

            if is_learn:
                delta = (f32(1.5) * mod)[:, None] * trace_new
                raw_w = wl + delta
                if clip_val is None:
                    w_new = raw_w
                    min_clip = np.zeros(n_live, dtype=np.int64)
                    max_clip = np.zeros(n_live, dtype=np.int64)
                else:
                    c_lim = f32(clip_val)
                    w_new = np.clip(raw_w, -c_lim, c_lim)
                    min_clip = np.count_nonzero(np.abs(raw_w) > f32(clip_val + tol), axis=1)
                    max_clip = np.count_nonzero(np.abs(raw_w) >= f32(clip_val - tol), axis=1)
            else:
                delta = np.zeros_like(wl)
                raw_w = wl
                w_new = wl
                min_clip = np.zeros(n_live, dtype=np.int64)
                max_clip = np.zeros(n_live, dtype=np.int64)

            assert np.array_equal(got_action[live, t], act), f"t={t}: action mismatch"
            assert np.array_equal(got_seen_here[live, t], occupied), f"t={t}: seen_here mismatch"
            assert np.array_equal(got_body[live, t], b_new), f"t={t}: body mismatch"
            assert np.array_equal(got_reserve[live, t], s_new), f"t={t}: reserve mismatch"
            assert np.array_equal(got_y[live, t], y_new), f"t={t}: y mismatch"
            assert np.array_equal(got_x[live, t], x_new), f"t={t}: x mismatch"
            assert np.array_equal(got_alive[live, t], alive_new), f"t={t}: alive mismatch"
            assert np.array_equal(got_eaten[live, t], eaten), f"t={t}: eaten mismatch"
            assert np.array_equal(got_spent[live, t], spent), f"t={t}: spent mismatch"

            clip_slice = got_clipped[live, t]
            assert np.all((clip_slice >= min_clip) & (clip_slice <= max_clip)), (
                f"t={t}: clipped count out of tolerance band"
            )
            if not is_learn:
                assert np.all(got_weights[live, t] == w_init[None, :]), f"t={t}: fixed weights mutated"
                if got_raw is not None:
                    assert np.all(got_raw[live, t] == w_init[None, :]), f"t={t}: fixed raw_weights mutated"
                assert np.all(clip_slice == 0), f"t={t}: fixed clipped nonzero"

            checks = [
                ("p_eat", float(np.max(np.abs(got_p_eat[live, t] - p_eat)))),
                ("weights", float(np.max(np.abs(got_weights[live, t] - w_new)))),
                ("reward", float(np.max(np.abs(got_reward[live, t] - reward)))),
                ("modulator", float(np.max(np.abs(got_mod[live, t] - mod)))),
                ("baseline", float(np.max(np.abs(got_base[live, t] - base_new)))),
                ("trace_max", float(np.max(np.abs(got_trace_max[live, t] - np.max(np.abs(trace_new), axis=1))))),
                ("delta_max", float(np.max(np.abs(got_delta_max[live, t] - np.max(np.abs(delta), axis=1))))),
            ]
            if got_raw is not None:
                checks.append(("raw_weights", float(np.max(np.abs(got_raw[live, t] - raw_w)))))

            for label, err in checks:
                assert err <= tol, f"t={t}: {label} max err={err}"
                if err > max_err:
                    max_err = err

            y[live] = y_new
            x[live] = x_new
            body[live] = b_new
            reserve[live] = s_new
            alive[live] = alive_new
            w[live] = w_new
            baseline[live] = base_new
            trace[live] = np.where(alive_new[:, None], trace_new, zero)
            cum_spent[live] += spent.astype(np.float64)

            if np.any(died_now):
                newly_dead = live[died_now]
                frozen_w[newly_dead] = got_weights[newly_dead, t]
                frozen_baseline[newly_dead] = got_base[newly_dead, t]

        grid_sum = grid.astype(np.float64).sum(axis=(1, 2))
        food_err = float(np.max(np.abs(got_food_total[:, t] - grid_sum)))
        assert food_err <= tol, f"t={t}: food_total err={food_err}"
        energy_err = float(
            np.max(
                np.abs(
                    got_food_total[:, t]
                    + body.astype(np.float64)
                    + reserve.astype(np.float64)
                    + cum_spent
                    - init_energy
                )
            )
        )
        assert energy_err <= tol, f"t={t}: energy residual={energy_err}"

    return float(max_err)


def check_numpy_gain(
    food: np.ndarray,
    noise: np.ndarray,
    res: Mapping[str, np.ndarray],
    *,
    gain: float,
    learn: bool,
    weight_clip: float | None = 16.0,
    tol: float = 5e-5,
) -> float:
    """Single-trajectory wrapper around the vectorized pure-NumPy reference checker."""
    food_b = np.asarray(food, dtype=np.float32)[None, :, :]
    noise_b = np.asarray(noise, dtype=np.float32)[None, :, :]
    res_b = {k: np.asarray(v)[None, ...] for k, v in res.items()}
    return check_numpy_gain_batch(
        food_b, noise_b, res_b, gain=gain, learn=learn, weight_clip=weight_clip, tol=tol
    )
