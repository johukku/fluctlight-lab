"""Independent pure-NumPy reference checker for experiment 10 (S, H, D, eval)."""
from __future__ import annotations

import numpy as np

_ARMS = ("S", "H", "D", "eval")
_DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))
_BASE_WEIGHTS = (1.5, 2.5, -3.0, 0.0, 0.0, 0.0, 1.5)


def check_numpy_sharing(food, noise, res, arm, *, eval_weights=None, tol=5e-5):
    """Rebuild the full trajectory without JAX and verify actions, updates, physics, death, and energy."""
    if not __debug__:
        raise RuntimeError("NumPy cross-check requires Python assertions")
    if arm not in _ARMS:
        raise ValueError(f"Unknown arm: {arm!r}. Expected one of {_ARMS}.")

    f32 = np.float32
    grid = np.array(food, dtype=f32, copy=True)
    noise_arr = np.asarray(noise, dtype=f32)
    if grid.shape != (16, 16) or not np.isfinite(grid).all():
        raise ValueError("Expected finite food[16,16]")
    if noise_arr.ndim != 2 or noise_arr.shape[1] != 5 or not np.isfinite(noise_arr).all():
        raise ValueError("Expected finite noise[T,5]")

    if arm == "eval":
        if eval_weights is None:
            raise ValueError("eval arm requires eval_weights[7]")
        w = np.array(eval_weights, dtype=f32, copy=True)
        if w.shape != (7,) or not np.isfinite(w).all():
            raise ValueError("Invalid fixed evaluation weights")
        w_fixed = w.copy()
    else:
        if eval_weights is not None:
            raise ValueError("Learning arms do not accept eval_weights")
        w = np.array(_BASE_WEIGHTS, dtype=f32)
        w_fixed = None

    for key, val in res.items():
        arr = np.asarray(val)
        assert np.isfinite(arr).all(), f"non-finite output in {key}"
    assert bool(np.all(np.asarray(res["finite"], dtype=bool))), "res['finite'] contains False"

    H, W = grid.shape
    T = noise_arr.shape[0]
    y, x = 8, 8
    B, S = f32(6.0), f32(2.0)
    baseline = f32(0.0)
    trace = np.zeros(7, dtype=f32)
    alive = True
    frozen_w = None
    frozen_baseline = None
    init_energy = float(np.sum(grid, dtype=np.float64)) + 8.0
    cum_spent = 0.0
    max_err = 0.0

    lr6_h = np.array([f32(0.75), f32(1.5), f32(1.5), f32(1.5), f32(1.5), f32(1.5)], dtype=f32)
    X = np.zeros((5, 6), dtype=f32)
    cost = f32(0.5625)
    zero = f32(0.0)
    one = f32(1.0)

    for t in range(T):
        if not alive:
            assert int(res["action"][t]) == -1, f"t={t}: dead action"
            assert not bool(res["alive"][t]), f"t={t}: dead alive"
            assert res["eaten"][t] == zero, f"t={t}: dead eaten"
            assert res["spent"][t] == zero, f"t={t}: dead spent"
            assert res["reward"][t] == zero, f"t={t}: dead reward"
            assert res["modulator"][t] == zero, f"t={t}: dead modulator"
            assert int(res["clipped"][t]) == 0, f"t={t}: dead clipped"
            assert res["body"][t] == zero and res["reserve"][t] == zero, f"t={t}: dead energy"
            assert np.array_equal(res["weights"][t], frozen_w), f"t={t}: weights not frozen"
            assert res["baseline"][t] == frozen_baseline, f"t={t}: baseline not frozen"
            energy_err = abs(float(res["food_total"][t]) + cum_spent - init_energy)
            assert energy_err <= tol, f"t={t}: post-death energy residual={energy_err}"
            continue

        seen_here = grid[y, x]
        occupied = bool(seen_here > zero)
        h = max(zero, one - B / f32(10.0))
        s = min(one, max(zero, S / f32(10.0)))

        X.fill(zero)
        for a, (dy, dx) in enumerate(_DIRS):
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W:
                m = grid[ny, nx] / f32(3.0)
                X[a, 0] = m
                X[a, 4] = h * m
                X[a, 5] = s * m
            else:
                X[a, 2] = one
        c = seen_here / f32(3.0)
        X[4, 1] = c
        X[4, 3] = one
        X[4, 4] = h * c
        X[4, 5] = s * c

        w_eff = w[:6].copy()
        if occupied:
            w_eff[0] = w[6]

        logits = X @ w_eff
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)
        p_eat = probs[4]
        action = int(np.argmax(logits + noise_arr[t]))

        if action < 4:
            dy, dx = _DIRS[action]
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W:
                y, x = ny, nx
            eaten = zero
        else:
            eaten = grid[y, x]
            grid[y, x] = zero
            to_body = min(eaten, max(f32(10.0) - B, zero))
            to_reserve = eaten - to_body
            B = B + to_body
            S = S + to_reserve

        total = B + S
        spent = min(total, cost)
        after = B - spent
        transfer = min(S, max(one - after, zero))
        if total <= cost:
            B = zero
            S = zero
            alive = False
        else:
            B = after + transfer
            S = S - transfer

        next_h = max(zero, one - B / f32(10.0))
        reward = h * h - next_h * next_h
        mod = reward - baseline
        baseline = baseline + f32(0.1) * mod

        onehot = np.zeros(5, dtype=f32)
        onehot[action] = one
        score6 = X.T @ (onehot - probs)

        if arm in ("S", "H"):
            t6 = f32(0.8) * trace[:6] + score6
            trace[:6] = t6
            trace[6] = t6[0]
            if arm == "S":
                delta6 = (f32(1.5) * mod) * t6
            else:
                delta6 = (lr6_h * mod) * t6
            raw_checked = w[:6] + delta6
            w6 = np.clip(raw_checked, f32(-4.0), f32(4.0))
            w[:6] = w6
            w[6] = w6[0]
            min_clip = int(np.count_nonzero(np.abs(raw_checked) > f32(4.0 + tol)))
            max_clip = int(np.count_nonzero(np.abs(raw_checked) >= f32(4.0 - tol)))
        elif arm == "eval" and w[0] == w[6]:
            trace[:6] = f32(0.8) * trace[:6] + score6
            min_clip = max_clip = 0
        elif arm == "D":
            score7 = np.array(
                [
                    zero if occupied else score6[0],
                    score6[1],
                    score6[2],
                    score6[3],
                    score6[4],
                    score6[5],
                    score6[0] if occupied else zero,
                ],
                dtype=f32,
            )
            trace = f32(0.8) * trace + score7
            raw_checked = w + (f32(1.5) * mod) * trace
            w = np.clip(raw_checked, f32(-4.0), f32(4.0))
            min_clip = int(np.count_nonzero(np.abs(raw_checked) > f32(4.0 + tol)))
            max_clip = int(np.count_nonzero(np.abs(raw_checked) >= f32(4.0 - tol)))
        else:
            score7 = np.array(
                [
                    zero if occupied else score6[0],
                    score6[1],
                    score6[2],
                    score6[3],
                    score6[4],
                    score6[5],
                    score6[0] if occupied else zero,
                ],
                dtype=f32,
            )
            trace = f32(0.8) * trace + score7
            min_clip = 0
            max_clip = 0

        cum_spent += float(spent)
        grid_sum = np.sum(grid, dtype=f32)
        energy_err = abs(float(res["food_total"][t]) + float(B) + float(S) + cum_spent - init_energy)

        assert int(res["action"][t]) == action, f"t={t}: action"
        assert bool(res["seen_here"][t]) == occupied, f"t={t}: seen_here"
        assert res["body"][t] == B, f"t={t}: body"
        assert res["reserve"][t] == S, f"t={t}: reserve"
        assert int(res["y"][t]) == y, f"t={t}: y"
        assert int(res["x"][t]) == x, f"t={t}: x"
        assert bool(res["alive"][t]) == alive, f"t={t}: alive"
        assert res["eaten"][t] == eaten, f"t={t}: eaten"
        assert res["spent"][t] == spent, f"t={t}: spent"
        assert abs(float(res["food_total"][t]) - float(grid_sum)) <= tol, f"t={t}: food_total"
        assert energy_err <= tol, f"t={t}: energy residual={energy_err}"
        got_clip = int(res["clipped"][t])
        assert min_clip <= got_clip <= max_clip, f"t={t}: clipped={got_clip} not in [{min_clip}, {max_clip}]"

        got_w = np.asarray(res["weights"][t], dtype=f32)
        if arm == "eval":
            assert np.array_equal(got_w, w_fixed), f"t={t}: eval weights mutated"
            assert got_clip == 0, f"t={t}: eval clipped nonzero"
        if arm in ("S", "H"):
            assert got_w[0] == got_w[6], f"t={t}: shared approach weights diverged"

        err_p = abs(float(res["p_eat"][t]) - float(p_eat))
        err_w = float(np.max(np.abs(got_w - w)))
        err_r = abs(float(res["reward"][t]) - float(reward))
        err_m = abs(float(res["modulator"][t]) - float(mod))
        err_b = abs(float(res["baseline"][t]) - float(baseline))
        err_t = abs(float(res["trace_max"][t]) - float(np.max(np.abs(trace))))
        for label, err in (
            ("p_eat", err_p),
            ("weights", err_w),
            ("reward", err_r),
            ("modulator", err_m),
            ("baseline", err_b),
            ("trace_max", err_t),
        ):
            assert err <= tol, f"t={t}: {label} err={err}"
            if err > max_err:
                max_err = err

        if not alive:
            frozen_w = np.array(res["weights"][t], copy=True)
            frozen_baseline = f32(res["baseline"][t])

    return float(max_err)
