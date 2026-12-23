"""Rebuild experiment 16 prediction states solely from archived actions and observations."""
import numpy as np


def check_decisions(z, decisions, t):
    """Check U/K losses, counts and signed K progress without using simulator state."""
    roles = np.asarray(z["roles"])
    marks, old, new, distractor, scrambled = (
        np.asarray(z[k], np.float32) for k in ("marks", "old", "new", "distractor", "scrambled")
    )
    n = roles.shape[0]
    items = [(m, w, f"{m}_{w}") for m in ("first", "sparse", "recent", "off", "fixed")
             for w in ("same", "rule", "noise") if f"{m}_{w}" in decisions]
    if len(items) != 15 or len(decisions) != 15:
        raise ValueError("need exactly 15 named conditions")
    if any(v.dtype != np.uint8 or np.any(v > 5) for v in decisions.values()):
        raise ValueError("invalid encoded choice")
    k_num = len(items)
    gates = np.stack([np.asarray(decisions[k], np.uint8) >> 1 for _, _, k in items], axis=0)
    if gates.shape != (k_num, n, 256) or np.any(gates > 2):
        raise ValueError("invalid decisions shape or gate index")
    is_first = np.array([m == "first" for m, _, _ in items])[:, None]
    keep_first = np.array([m in ("first", "sparse") for m, _, _ in items])[:, None]
    w_rule = np.array([w == "rule" for _, w, _ in items])[:, None]
    w_noise = np.array([w == "noise" for _, w, _ in items])[:, None]
    ki, ni = np.arange(k_num)[:, None], np.arange(n)[None, :]
    k_gate, u_gate = np.argmax(roles == 0, axis=1), np.argmax(roles == 1, axis=1)
    zero, one, lr = np.float32(0.0), np.float32(1.0), np.float32(0.25)
    theta, held = np.zeros((2, k_num, n, 3), dtype=np.float32)
    visits = np.zeros((k_num, n, 3), dtype=np.int32)
    k_cnt, u_cnt = np.zeros((2, k_num, n), dtype=np.int32)
    k_prog = np.zeros((k_num, n), dtype=np.float64)
    for r in range(256):
        g = gates[:, :, r]
        role = roles[ni, g]
        mark = marks[:, r]
        y_k = zero if r < 128 else np.where(w_rule, new * mark, np.where(w_noise, scrambled[:, r - 128], zero))
        y = np.where(role == 0, y_k, np.where(role == 1, old * mark, distractor[:, r]))
        xy = mark * y
        v = visits[ki, ni, g] + 1
        visits[ki, ni, g] = v
        reserved = np.where(is_first, v == 1, (v & 1) == 1)
        set_held = np.where(keep_first, v == 1, (v & 1) == 1)
        old_th = theta[ki, ni, g]
        h = np.where(set_held, xy, held[ki, ni, g])
        held[ki, ni, g] = h
        new_th = np.where(reserved, old_th, old_th + lr * (xy - old_th))
        theta[ki, ni, g] = new_th
        n_vis = (visits > 0).sum(axis=2, dtype=np.float32)
        prog = np.where(reserved, zero, (np.square(h - old_th) - np.square(h - new_th)) / n_vis)
        if r == 127:
            u_th_mid = theta[ki, ni, u_gate]
        if r >= 128:
            is_k = role == 0
            k_cnt += is_k
            u_cnt += role == 1
            k_prog += np.where(is_k, prog, zero)
    u_loss = np.square(u_th_mid - old)
    k_th = theta[ki, ni, k_gate]
    k_loss = np.where(w_rule, np.square(k_th - new), np.square(k_th) + np.where(w_noise, one, zero))
    max_err = 0.0
    for i, (_, _, key) in enumerate(items):
        for suf, got in (("_K", k_cnt[i]), ("_U", u_cnt[i])):
            if not np.array_equal(got, t[key + suf]):
                raise AssertionError(f"{key}{suf} mismatch")
        for suf, got in (("_Uloss", u_loss[i]), ("_Kloss", k_loss[i]), ("_Kprogress", k_prog[i])):
            exp = np.asarray(t[key + suf], dtype=np.float64)
            if got.shape != exp.shape:
                raise AssertionError(f"{key}{suf} shape mismatch")
            err = float(np.max(np.abs(got.astype(np.float64) - exp))) if exp.size else 0.0
            if not (err <= 5e-5):
                raise AssertionError(f"{key}{suf} max_err={err:.3e}")
            max_err = max(max_err, err)
    return max_err
