"""Independent recount from recorded actions. Gemini Neon, reviewed by Astra."""

import numpy as np


def verify(z, tol=5e-5):
    keys = ("action", "x", "y", "alive", "progress", "delivered", "reward", "baseline")
    action, x, y, alive, progress, delivered, reward, baseline = (np.asarray(z[k]) for k in keys)
    split = np.asarray(z["split"])
    N = action.shape[0] if action.ndim == 3 else -1
    if not (
        N > 0
        and all(a.shape == (N, 4, 96) for a in (action, x, y, alive, progress, delivered, reward, baseline))
        and split.shape == (N, 96)
    ):
        raise AssertionError("invalid shapes")

    sp = split.astype(bool)
    split_ok = bool(np.all((split == 0) | (split == 1)) and np.all(sp.reshape(N, 24, 4).sum(axis=2) == 1))
    dx = np.array([0, 1, 0, -1, 0, 0], dtype=np.int16)
    dy = np.array([-1, 0, 1, 0, 0, 0], dtype=np.int16)
    sx = np.full((N, 4), 8, dtype=np.int16)
    sy = sx.copy()
    b = np.zeros((N, 4), dtype=np.float64)
    act = np.ones((N, 4), dtype=bool)
    seen_eval = np.zeros(N, dtype=bool)
    pos = np.empty((N, 4, 15), dtype=np.uint8)
    pos[:, :, 0] = 8 * 16 + 8

    alive_ok = alive14_ok = action_ok = finite_ok = True
    pos_err = zero_err = off_err = all_err = base_err = 0.0

    def merr(cur, v):
        return v if np.isnan(v) or v > cur else cur

    for t in range(96):
        al_raw = alive[:, :, t]
        al = al_raw.astype(bool)
        alive_ok &= bool(np.all((al_raw == 0) | (al_raw == 1)) and np.all(al <= act))
        if t < 14:
            alive14_ok &= bool(np.all(al))
        a = action[:, :, t]
        valid_a = (a >= 0) & (a <= 4) & (a == np.floor(a))
        action_ok &= bool(np.all(np.where(act, valid_a, a == -1)))
        idx = np.where(act & valid_a, a, 5).astype(np.intp)
        sx = np.clip(sx + dx[idx], 0, 15)
        sy = np.clip(sy + dy[idx], 0, 15)
        pos_err = merr(pos_err, float(np.max(np.abs(x[:, :, t].astype(np.float64) - sx))))
        pos_err = merr(pos_err, float(np.max(np.abs(y[:, :, t].astype(np.float64) - sy))))
        if t < 14:
            pos[:, :, t + 1] = sx * 16 + sy

        pr = progress[:, :, t].astype(np.float64)
        dl = delivered[:, :, t].astype(np.float64)
        rw = reward[:, :, t].astype(np.float64)
        bs = baseline[:, :, t].astype(np.float64)
        finite_ok &= bool(np.all(np.isfinite(pr) & np.isfinite(dl) & np.isfinite(rw) & np.isfinite(bs)))
        zmask = (sp[:, t] | (~seen_eval))[:, None] | (~act)
        seen_eval |= sp[:, t]
        zero_err = merr(zero_err, float(np.max(np.where(zmask, np.maximum(np.abs(pr), np.abs(dl)), 0.0))))
        off_err = merr(off_err, float(np.max(np.abs(dl[:, 0]))))
        all_err = merr(all_err, float(np.max(np.abs(dl[:, 1] - pr[:, 1]))))
        b = np.where(act, b + 0.1 * (rw + dl - b), b)
        base_err = merr(base_err, float(np.max(np.abs(bs - b))))
        act = al

    max_err = {
        "pos": pos_err,
        "zero_prog_deliv": zero_err,
        "off_deliv": off_err,
        "all_diff": all_err,
        "baseline": base_err,
    }
    checks = {
        "split": split_ok,
        "alive": alive_ok,
        "alive14": alive14_ok,
        "action": action_ok,
        "finite": finite_ok,
        **{k: v <= tol for k, v in max_err.items()},
    }
    if not all(checks.values()):
        raise AssertionError({"checks": checks, "max_err": max_err})

    abab = (
        (pos[:, :, :-3] == pos[:, :, 2:-1])
        & (pos[:, :, 1:-2] == pos[:, :, 3:])
        & (pos[:, :, :-3] != pos[:, :, 1:-2])
    ).sum(axis=2, dtype=np.int16)
    d = abab[:, 1] - abab[:, 0]
    return {
        "ok": True,
        "checks": checks,
        "max_err": max_err,
        "all_minus_off": {
            "mean": float(d.mean()),
            "sd": float(d.std(ddof=1)),
            "pos": int((d > 0).sum()),
            "tie": int((d == 0).sum()),
            "neg": int((d < 0).sum()),
        },
        "counts": abab,
    }
