import numpy as np


def check_numpy(food, noise, res, learn, cut, *, scale=1.0, forced=None, eval_weights=None):
    """Rebuild the entire trajectory without JAX, including the step of death."""
    if not __debug__:
        raise RuntimeError("NumPy cross-check requires Python assertions")
    f32 = np.float32
    grid = np.array(food, dtype=f32, copy=True)
    H, W = grid.shape
    T = noise.shape[0]
    dirs = ((-1, 0), (0, 1), (1, 0), (0, -1))

    y, x = 8, 8
    B, S = f32(6.0), f32(2.0)
    w = np.array([1.5, 2.5, -3.0, 0.0, 0.0, 0.0], dtype=f32)
    w *= f32(scale)
    if eval_weights is not None:
        w = np.array(eval_weights, dtype=f32, copy=True)
        if learn or cut or scale != 1 or forced is not None or w.shape != (6,) or not np.isfinite(w).all():
            raise ValueError("Invalid fixed evaluation policy")
    baseline = f32(0.0)
    trace = np.zeros(6, dtype=f32)
    alive = True
    frozen_w = None
    max_err = 0.0
    tol = 5e-5

    for t in range(T):
        if not alive:
            assert int(res["action"][t]) == -1, f"t={t}: dead action"
            assert not bool(res["alive"][t]), f"t={t}: dead alive"
            assert res["eaten"][t] == f32(0.0), f"t={t}: dead eaten"
            assert np.array_equal(res["weights"][t], frozen_w), f"t={t}: weights not frozen"
            continue

        seen_here = grid[y, x]
        h = max(f32(0.0), f32(1.0) - B / f32(10.0))
        s = min(f32(1.0), S / f32(10.0))

        X = np.zeros((5, 6), dtype=f32)
        for a, (dy, dx) in enumerate(dirs):
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W:
                m = grid[ny, nx] / f32(3.0)
                X[a] = (m, f32(0.0), f32(0.0), f32(0.0), h * m, s * m)
            else:
                X[a, 2] = f32(1.0)
        c = seen_here / f32(3.0)
        X[4] = (f32(0.0), c, f32(0.0), f32(1.0), h * c, s * c)

        w_sel = w.copy()
        if cut and seen_here == f32(0.0):
            w_sel[3] = f32(0.0)

        logits = X @ w_sel
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)
        p_eat = probs[4]
        action = int(np.argmax(logits + np.asarray(noise[t], dtype=f32)))

        if action < 4:
            dy, dx = dirs[action]
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W:
                y, x = ny, nx
            eaten = f32(0.0)
        else:
            eaten = grid[y, x]
            grid[y, x] = f32(0.0)
            total_B = B + eaten
            B = min(f32(10.0), total_B)
            S = S + (total_B - B)

        B = B - f32(0.5625)
        transfer = min(S, max(f32(0), f32(1) - B))
        B, S = B + transfer, S - transfer
        if B <= 0:
            B = S = f32(0)
            alive = False

        next_h = max(f32(0.0), f32(1.0) - B / f32(10.0))
        mod = h * h - next_h * next_h - baseline
        baseline = baseline + f32(0.1) * mod
        if forced is not None:
            mod = forced[t]
            assert res["modulator"][t] == mod, f"t={t}: forced signal"
            assert abs(res["baseline"][t] - baseline) <= tol, f"t={t}: own baseline"
        trace = f32(0.8) * trace + X[action] - probs @ X
        if learn:
            w = np.clip(w + f32(1.5) * mod * trace, f32(-4.0), f32(4.0))

        assert int(res["action"][t]) == action, f"t={t}: action"
        assert res["seen_here"][t] == (seen_here > 0), f"t={t}: seen_here"
        assert res["body"][t] == B, f"t={t}: body"
        assert res["reserve"][t] == S, f"t={t}: reserve"
        assert int(res["y"][t]) == y, f"t={t}: y"
        assert int(res["x"][t]) == x, f"t={t}: x"
        assert bool(res["alive"][t]) == alive, f"t={t}: alive"
        assert res["eaten"][t] == eaten, f"t={t}: eaten"

        err_p = abs(float(res["p_eat"][t]) - float(p_eat))
        err_w = float(np.max(np.abs(np.asarray(res["weights"][t], dtype=f32) - w)))
        assert err_p <= tol, f"t={t}: p_eat err={err_p}"
        assert err_w <= tol, f"t={t}: weights err={err_w}"
        max_err = max(max_err, err_p, err_w)

        if not alive:
            frozen_w = np.array(res["weights"][t], copy=True)

    return float(max_err)
