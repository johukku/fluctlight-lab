"""Independent pure-NumPy vectorized reference checker for experiment 12."""
from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np

_ARMS = ("F", "S", "D")
_BASE_WEIGHTS_6 = (1.5, 2.5, -3.0, 0.0, 0.0, 0.0)
_BASE_WEIGHTS_10 = (1.5, 2.5, -3.0, 0.0, 0.0, 0.0, 1.5, 2.5, 0.0, 0.0)
_DY = np.array([-1, 0, 1, 0, 0], dtype=np.int32)
_DX = np.array([0, 1, 0, -1, 0], dtype=np.int32)
_REQUIRED_KEYS = (
    "action",
    "y",
    "x",
    "alive",
    "body",
    "reserve",
    "eaten",
    "spent",
    "food_total",
    "reward",
    "modulator",
    "baseline",
    "weights",
    "raw_weights",
    "clipped",
    "finite",
    "trace_max",
    "p_eat",
    "here",
    "consumed",
)


def _is_bool_like(value: object) -> bool:
    return isinstance(value, (bool, np.bool_))


def check_batch(
    labels: np.ndarray,
    noise: np.ndarray,
    nutrient: int,
    arm: str,
    res: Mapping[str, np.ndarray],
    *,
    eval_weights: np.ndarray | None = None,
    season: tuple[int, bool, str] | None = None,
    tol: float = 5e-5,
) -> float:
    """Independently rebuild N trajectories in pure NumPy and return max absolute float error."""
    if not __debug__:
        raise RuntimeError("NumPy cross-check requires Python assertions")

    if not isinstance(arm, str) or arm not in _ARMS:
        raise ValueError(f"Unknown arm: {arm!r}. Expected one of {_ARMS}.")
    if isinstance(nutrient, bool) or not isinstance(nutrient, int) or nutrient not in (1, 2):
        raise ValueError(f"nutrient must be Python int 1 or 2, got {nutrient!r}")
    if _is_bool_like(tol):
        raise ValueError("tol must be a finite non-negative real number")
    tol_val = float(tol)
    if not math.isfinite(tol_val) or tol_val < 0.0:
        raise ValueError(f"tol must be finite and non-negative, got {tol!r}")

    f32 = np.float32
    zero = f32(0.0)
    one = f32(1.0)
    cost = f32(0.5625)
    clip_val = 16.0
    clip_lim = f32(clip_val)

    labels_raw = np.asarray(labels)
    if (
        labels_raw.ndim != 3
        or labels_raw.shape[0] < 1
        or labels_raw.shape[1:] != (16, 16)
        or not np.issubdtype(labels_raw.dtype, np.integer)
    ):
        raise ValueError("Expected integer labels[N>=1, 16, 16]")
    label_grid = np.array(labels_raw, dtype=np.int32, copy=True)
    if np.any((label_grid < 0) | (label_grid > 2)):
        raise ValueError("labels must contain only values in {0, 1, 2}")
    n_worlds, height, width = label_grid.shape

    noise_arr = np.asarray(noise, dtype=f32)
    if (
        noise_arr.ndim != 3
        or noise_arr.shape[0] != n_worlds
        or noise_arr.shape[1] < 1
        or noise_arr.shape[2] != 5
        or not np.isfinite(noise_arr).all()
    ):
        raise ValueError(f"Expected finite noise[{n_worlds}, T>=1, 5]")
    steps = int(noise_arr.shape[1])
    cut, flip, mode = steps, False, "full"
    if season is not None:
        if not isinstance(season, tuple) or len(season) != 3:
            raise ValueError("invalid season")
        cut, flip, mode = season
        if (type(cut) is not int or not 0 < cut < steps or type(flip) is not bool
                or not isinstance(mode, str) or mode not in ("full", "hold", "common")
                or arm != "D" or eval_weights is not None):
            raise ValueError("invalid season conditions")

    n_weights = 10 if arm == "D" else 6
    if eval_weights is None:
        base_vec = np.array(
            _BASE_WEIGHTS_10 if arm == "D" else _BASE_WEIGHTS_6, dtype=f32
        )
        w_init = np.broadcast_to(base_vec, (n_worlds, n_weights)).copy()
        is_learn = arm in ("S", "D")
    else:
        w_init = np.array(eval_weights, dtype=f32, copy=True)
        if w_init.shape != (n_worlds, n_weights) or not np.isfinite(w_init).all():
            raise ValueError(f"Expected finite eval_weights[{n_worlds}, {n_weights}]")
        is_learn = False

    for key in _REQUIRED_KEYS:
        assert key in res, f"missing required key {key!r}"
    for key, val in res.items():
        arr = np.asarray(val)
        assert np.isfinite(arr).all(), f"non-finite output in {key}"
    assert bool(np.all(np.asarray(res["finite"], dtype=bool))), "res['finite'] contains False"

    for key in _REQUIRED_KEYS:
        expected_shape = (
            (n_worlds, steps, n_weights)
            if key in ("weights", "raw_weights")
            else (n_worlds, steps)
        )
        got_shape = np.asarray(res[key]).shape
        assert got_shape == expected_shape, (
            f"unexpected shape for {key}: {got_shape} != {expected_shape}"
        )

    food_grid = np.where(label_grid == nutrient, f32(3.0), zero).astype(f32)
    eaten_mask = np.zeros((n_worlds, height, width), dtype=bool)
    consumed_mask = np.zeros((n_worlds, height, width), dtype=bool)

    w = w_init.copy()
    baseline = np.zeros(n_worlds, dtype=f32)
    trace = np.zeros((n_worlds, n_weights), dtype=f32)
    y = np.full(n_worlds, 8, dtype=np.int32)
    x = np.full(n_worlds, 8, dtype=np.int32)
    body = np.full(n_worlds, f32(6.0), dtype=f32)
    reserve = np.full(n_worlds, f32(2.0), dtype=f32)
    alive = np.ones(n_worlds, dtype=bool)

    frozen_w = np.empty((n_worlds, n_weights), dtype=f32)
    frozen_baseline = np.empty(n_worlds, dtype=f32)
    frozen_food_total = np.empty(n_worlds, dtype=np.float64)
    init_energy = food_grid.astype(np.float64).sum(axis=(1, 2)) + 8.0
    cum_spent = np.zeros(n_worlds, dtype=np.float64)
    cum_eaten = np.zeros(n_worlds, dtype=np.float64)
    max_err = 0.0

    got_action = np.asarray(res["action"])
    got_y = np.asarray(res["y"])
    got_x = np.asarray(res["x"])
    got_alive = np.asarray(res["alive"], dtype=bool)
    got_body = np.asarray(res["body"], dtype=f32)
    got_reserve = np.asarray(res["reserve"], dtype=f32)
    got_eaten = np.asarray(res["eaten"], dtype=f32)
    got_spent = np.asarray(res["spent"], dtype=f32)
    got_food_total = np.asarray(res["food_total"], dtype=np.float64)
    got_reward = np.asarray(res["reward"], dtype=f32)
    got_mod = np.asarray(res["modulator"], dtype=f32)
    got_base = np.asarray(res["baseline"], dtype=f32)
    got_weights = np.asarray(res["weights"], dtype=f32)
    got_raw = np.asarray(res["raw_weights"], dtype=f32)
    got_clipped = np.asarray(res["clipped"])
    got_trace_max = np.asarray(res["trace_max"], dtype=f32)
    got_p_eat = np.asarray(res["p_eat"], dtype=f32)
    got_here = np.asarray(res["here"])
    got_consumed = np.asarray(res["consumed"])

    for t in range(steps):
        if t == cut and flip:
            label_grid = np.array([0, 2, 1], dtype=np.int32)[label_grid]
        alive_before = alive.copy()
        dead = np.flatnonzero(~alive_before)
        if dead.size > 0:
            assert np.all(got_action[dead, t] == -1), f"t={t}: dead action"
            assert not np.any(got_alive[dead, t]), f"t={t}: dead alive"
            assert np.all(got_body[dead, t] == zero) and np.all(got_reserve[dead, t] == zero), (
                f"t={t}: dead energy"
            )
            assert np.all(got_y[dead, t] == y[dead]) and np.all(got_x[dead, t] == x[dead]), (
                f"t={t}: dead position moved"
            )
            assert np.all(got_eaten[dead, t] == zero), f"t={t}: dead eaten"
            assert np.all(got_spent[dead, t] == zero), f"t={t}: dead spent"
            assert np.all(got_reward[dead, t] == zero), f"t={t}: dead reward"
            assert np.all(got_mod[dead, t] == zero), f"t={t}: dead modulator"
            assert np.all(got_clipped[dead, t] == 0), f"t={t}: dead clipped"
            assert np.all(got_trace_max[dead, t] == zero), f"t={t}: dead trace_max"
            assert np.all(got_p_eat[dead, t] == zero), f"t={t}: dead p_eat"
            assert np.all(got_here[dead, t] == 0), f"t={t}: dead here"
            assert np.all(got_consumed[dead, t] == 0), f"t={t}: dead consumed"
            assert np.array_equal(got_weights[dead, t], frozen_w[dead]), f"t={t}: weights not frozen"
            assert np.array_equal(got_raw[dead, t], frozen_w[dead]), f"t={t}: raw_weights not frozen"
            assert np.array_equal(got_base[dead, t], frozen_baseline[dead]), (
                f"t={t}: baseline not frozen"
            )
            assert np.array_equal(got_food_total[dead, t], frozen_food_total[dead]), (
                f"t={t}: food_total not frozen"
            )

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

            here_label = label_grid[live, yl, xl]
            h = np.maximum(zero, one - bl / f32(10.0))
            s = np.minimum(one, np.maximum(zero, sl / f32(10.0)))

            X = np.zeros((n_live, 5, n_weights), dtype=f32)
            if arm == "D":
                for a in range(4):
                    ny = yl + _DY[a]
                    nx = xl + _DX[a]
                    in_b = (ny >= 0) & (ny < height) & (nx >= 0) & (nx < width)
                    ny_c = np.clip(ny, 0, height - 1)
                    nx_c = np.clip(nx, 0, width - 1)
                    adj_lab = np.where(in_b, label_grid[live, ny_c, nx_c], 0)
                    m_a = np.where(adj_lab == 1, one, zero)
                    m_b = np.where(adj_lab == 2, one, zero)
                    X[:, a, 0] = m_a
                    X[:, a, 2] = np.where(in_b, zero, one)
                    X[:, a, 4] = h * m_a
                    X[:, a, 5] = s * m_a
                    X[:, a, 6] = m_b
                    X[:, a, 8] = h * m_b
                    X[:, a, 9] = s * m_b
                c_a = np.where(here_label == 1, one, zero)
                c_b = np.where(here_label == 2, one, zero)
                X[:, 4, 1] = c_a
                X[:, 4, 3] = one
                X[:, 4, 4] = h * c_a
                X[:, 4, 5] = s * c_a
                X[:, 4, 7] = c_b
                X[:, 4, 8] = h * c_b
                X[:, 4, 9] = s * c_b
            else:
                for a in range(4):
                    ny = yl + _DY[a]
                    nx = xl + _DX[a]
                    in_b = (ny >= 0) & (ny < height) & (nx >= 0) & (nx < width)
                    ny_c = np.clip(ny, 0, height - 1)
                    nx_c = np.clip(nx, 0, width - 1)
                    m = np.where(in_b & (label_grid[live, ny_c, nx_c] > 0), one, zero)
                    X[:, a, 0] = m
                    X[:, a, 2] = np.where(in_b, zero, one)
                    X[:, a, 4] = h * m
                    X[:, a, 5] = s * m
                c = np.where(here_label > 0, one, zero)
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
            depleted_food = eaten_mask[live, y_new, x_new]
            assert not np.any(depleted_food & (got_eaten[live, t] > zero)), (
                f"t={t}: duplicate eating on depleted cell"
            )
            depleted_label = consumed_mask[live, y_new, x_new]
            assert not np.any(depleted_label & (got_consumed[live, t] != 0)), (
                f"t={t}: duplicate consumption on cleared cell"
            )

            eaten = np.where(eat, food_grid[live, y_new, x_new], zero)
            consumed = np.where(eat, label_grid[live, y_new, x_new], np.int32(0))
            if np.any(eat):
                eat_idx = live[eat]
                ey = y_new[eat]
                ex = x_new[eat]
                food_grid[eat_idx, ey, ex] = zero
                label_grid[eat_idx, ey, ex] = np.int32(0)
                ate_pos = eaten[eat] > zero
                if np.any(ate_pos):
                    eaten_mask[eat_idx[ate_pos], ey[ate_pos], ex[ate_pos]] = True
                cons_pos = consumed[eat] != 0
                if np.any(cons_pos):
                    consumed_mask[eat_idx[cons_pos], ey[cons_pos], ex[cons_pos]] = True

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
                if t >= cut:
                    if mode == "hold":
                        delta.fill(0)
                    elif mode == "common":
                        for left, right in ((0, 6), (1, 7), (4, 8), (5, 9)):
                            delta[:, left] = (delta[:, left] + delta[:, right]) / 2
                            delta[:, right] = delta[:, left]
                raw_w = wl + delta
                w_new = np.clip(raw_w, -clip_lim, clip_lim)
                min_clip = np.count_nonzero(np.abs(raw_w) > f32(clip_val + tol_val), axis=1)
                max_clip = np.count_nonzero(np.abs(raw_w) >= f32(clip_val - tol_val), axis=1)
            else:
                raw_w = wl
                w_new = wl
                min_clip = np.zeros(n_live, dtype=np.int64)
                max_clip = np.zeros(n_live, dtype=np.int64)

            assert np.array_equal(got_action[live, t], act), f"t={t}: action mismatch"
            assert np.array_equal(got_y[live, t], y_new), f"t={t}: y mismatch"
            assert np.array_equal(got_x[live, t], x_new), f"t={t}: x mismatch"
            assert np.array_equal(got_alive[live, t], alive_new), f"t={t}: alive mismatch"
            assert np.array_equal(got_body[live, t], b_new), f"t={t}: body mismatch"
            assert np.array_equal(got_reserve[live, t], s_new), f"t={t}: reserve mismatch"
            assert np.array_equal(got_eaten[live, t], eaten), f"t={t}: eaten mismatch"
            assert np.array_equal(got_spent[live, t], spent), f"t={t}: spent mismatch"
            assert np.array_equal(got_here[live, t], here_label), f"t={t}: here mismatch"
            assert np.array_equal(got_consumed[live, t], consumed), f"t={t}: consumed mismatch"

            clip_slice = got_clipped[live, t]
            assert np.all((clip_slice >= min_clip) & (clip_slice <= max_clip)), (
                f"t={t}: clipped count out of tolerance band"
            )
            if is_learn:
                got_w_live = got_weights[live, t]
                got_raw_live = got_raw[live, t]
                assert np.array_equal(
                    got_w_live, np.clip(got_raw_live, -clip_lim, clip_lim)
                ), f"t={t}: weights != clip(raw_weights, ±16)"
                assert np.array_equal(
                    clip_slice, np.count_nonzero(got_w_live != got_raw_live, axis=1)
                ), f"t={t}: clipped != count(weights != raw_weights)"
            else:
                assert np.array_equal(got_weights[live, t], w_init[live]), (
                    f"t={t}: fixed weights mutated"
                )
                assert np.array_equal(got_raw[live, t], w_init[live]), (
                    f"t={t}: fixed raw_weights mutated"
                )
                assert np.all(clip_slice == 0), f"t={t}: fixed clipped nonzero"

            checks = (
                ("p_eat", float(np.max(np.abs(got_p_eat[live, t] - p_eat)))),
                ("weights", float(np.max(np.abs(got_weights[live, t] - w_new)))),
                ("raw_weights", float(np.max(np.abs(got_raw[live, t] - raw_w)))),
                ("reward", float(np.max(np.abs(got_reward[live, t] - reward)))),
                ("modulator", float(np.max(np.abs(got_mod[live, t] - mod)))),
                ("baseline", float(np.max(np.abs(got_base[live, t] - base_new)))),
                (
                    "trace_max",
                    float(
                        np.max(
                            np.abs(got_trace_max[live, t] - np.max(np.abs(trace_new), axis=1))
                        )
                    ),
                ),
            )
            for label, err in checks:
                assert err <= tol_val, f"t={t}: {label} max err={err}"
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
            cum_eaten[live] += eaten.astype(np.float64)

            if np.any(died_now):
                newly_dead = live[died_now]
                frozen_w[newly_dead] = got_weights[newly_dead, t]
                frozen_baseline[newly_dead] = got_base[newly_dead, t]
                frozen_food_total[newly_dead] = got_food_total[newly_dead, t]

        grid_sum = food_grid.astype(np.float64).sum(axis=(1, 2))
        food_err = float(np.max(np.abs(got_food_total[:, t] - grid_sum)))
        assert food_err <= tol_val, f"t={t}: food_total err={food_err}"
        if food_err > max_err:
            max_err = food_err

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
        assert energy_err <= tol_val, f"t={t}: energy residual={energy_err}"
        agent_err = float(
            np.max(
                np.abs(
                    body.astype(np.float64)
                    + reserve.astype(np.float64)
                    - (8.0 + cum_eaten - cum_spent)
                )
            )
        )
        assert agent_err <= tol_val, f"t={t}: agent energy residual={agent_err}"

    return float(max_err)
