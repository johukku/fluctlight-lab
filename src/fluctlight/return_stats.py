"""Exp 27 preparation. CPU-only scoring of recorded paths, separate from policy inputs."""
from statistics import NormalDist

import numpy as np

from fluctlight.knowing_stats import redraw
from fluctlight.observer_reference import check_prediction

CHECKPOINT = 14
LIMIT = .02
PRECISION = .005
TOLERANCE = 5e-5


def crossings(y, x, actions):
    """Count opportunities and ABAB windows on the last axis, including held-out actions."""
    y, x, actions = map(np.asarray, (y, x, actions))
    if y.shape != x.shape or y.shape != actions.shape or y.ndim < 1:
        raise ValueError("Positions and actions need identical time axes")
    if y.shape[-1] < 3:
        raise ValueError("At least three actions are required")
    live = actions >= 0
    if np.any(live[..., 1:] & ~live[..., :-1]):
        raise ValueError("A dead individual acted again")
    pos = np.stack((y, x), axis=-1).astype(np.int32)
    delta = np.diff(pos, axis=-2, prepend=np.full_like(pos[..., :1, :], 8))
    # The first position in the log is AFTER the first action. Add the initial position once.
    ab, ba, last = delta[..., :-2, :], delta[..., 1:-1, :], delta[..., 2:, :]
    opened = live[..., 2:] & np.any(ab != 0, axis=-1) & np.all(ab == -ba, axis=-1)
    completed = opened & np.all(ab == last, axis=-1)
    return opened.sum(axis=-1), completed.sum(axis=-1)


def primary_rows(history):
    """Input [world, condition, time] in the fixed order off, all, visual, body."""
    actions = np.asarray(history["action"])
    if actions.ndim != 3 or actions.shape[1] != 4 or actions.shape[-1] < CHECKPOINT:
        raise ValueError("Need all four conditions through step 14")
    if not np.all(history["alive"][..., :CHECKPOINT]) or np.any(actions[..., :CHECKPOINT] < 0):
        raise ValueError("Death or missing action in primary window")
    opportunities, counts = crossings(*(history[k][..., :CHECKPOINT] for k in ("y", "x", "action")))
    off, full, visual, body = counts.T
    return {"opportunities": opportunities, "counts": counts, "difference": full-off,
            "interaction": full-visual-body+off}


def required_worlds(dev):
    """Round the development estimate up once. Never use the confirmation SD here."""
    x = np.asarray(dev, dtype=float)
    if x.shape != (512,) or not np.isfinite(x).all():
        raise ValueError("Development requires 512 finite paired differences")
    spread = x.std(ddof=1)
    need = 1.2*(1.96*spread/PRECISION)**2
    n = int(np.clip(1024*np.ceil(need/1024), 4096, 16384))
    return {"units": n, "sd": float(spread), "half": float(1.96*spread/np.sqrt(n)),
            "zero_spread": bool(spread == 0)}


def decision(normal, bootstrap, *, informative):
    """Strict boundaries. Neither zero variability nor an inactive path proves equivalence."""
    limits = np.asarray([normal, bootstrap], dtype=float)
    if limits.shape != (2, 2) or not np.isfinite(limits).all() or (limits[:, 0] > limits[:, 1]).any():
        raise ValueError("Invalid confidence intervals")
    lo, hi = limits[:, 0].min(), limits[:, 1].max()
    if not informative:
        return "hold"
    if lo > -LIMIT and hi < LIMIT:
        return "within"
    if lo > LIMIT:
        return "increase"
    if hi < -LIMIT:
        return "decrease"
    return "hold"


def assess(history):
    """Recount paired worlds. Only signals before action 14 can affect the primary window."""
    x = primary_rows(history)["difference"].astype(float)
    if len(x) < 2:
        raise ValueError("Need multiple worlds")
    actions = history["action"][:, :2, :CHECKPOINT]
    different = np.any(actions[:, 0] != actions[:, 1], axis=-1)
    delivered = np.any(history["delivered"][:, 1, :CHECKPOINT-1] != 0, axis=-1)
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    half = NormalDist().inv_cdf(.975)*sd/np.sqrt(len(x))
    normal = [mean-half, mean+half]
    boot = np.quantile(redraw(x[:, None], reps=20_000, seed=27, block=32),
                       [.025, .975], method="linear").tolist()
    ok = sd > 0 and different.any() and delivered.any()
    return {
        "n": len(x), "mean": mean, "sd": sd, "positive": int((x > 0).sum()), "ties": int((x == 0).sum()),
        "negative": int((x < 0).sum()), "changed": int(different.sum()), "exposed": int(delivered.sum()),
        "normal": normal, "bootstrap": boot, "verdict": decision(normal, boot, informative=ok),
    }


def check_tape(r, split):
    """One four-condition tape. Check storage and modulators independently of condition masks."""
    split = np.asarray(split)
    if split.dtype != np.bool_ or r["action"].shape != (4, len(split)):
        raise ValueError("Expected four arms on a shared boolean tape")
    if not r["finite"].all():
        raise ValueError("Nonfinite rollout")
    if len(split) < 1 or len(split) > 96:
        raise ValueError("Bad tape length")
    complete = len(split) // 4
    if (split[:4*complete].reshape(complete, 4).sum(1) != 1).any() or split[4*complete:].sum() > 1:
        raise ValueError("Only one held example per four steps")
    active = r["action"] >= 0
    stored, trained = active & split, active & ~split
    np.testing.assert_array_equal(r["stored"], stored)
    np.testing.assert_array_equal(r["trained"], trained)
    np.testing.assert_array_equal(r["valid_eval"], stored.cumsum(axis=1))
    np.testing.assert_array_equal(r["empty_eval"], trained & (r["valid_eval"] == 0))
    np.testing.assert_array_equal(r["progress"][~trained | r["empty_eval"]], 0.)
    np.testing.assert_array_equal(r["exchange"][~stored], 0.)
    np.testing.assert_array_equal(r["components"][~trained | r["empty_eval"]], 0.)
    np.testing.assert_array_equal(r["components"][r["same_action"] == 0], 0.)
    np.testing.assert_array_equal(active[:, 0], True)
    np.testing.assert_array_equal(active[:, 1:], r["alive"][:, :-1])
    expected = np.stack([np.zeros(len(split)), r["components"][1].sum(-1),
                         r["components"][2, :, :18].sum(-1), r["components"][3, :, 18:].sum(-1)])
    np.testing.assert_allclose(r["delivered"], expected, atol=TOLERANCE, rtol=0)
    np.testing.assert_allclose(r["combined"], r["reward"]+expected, atol=TOLERANCE, rtol=0)
    np.testing.assert_allclose(r["progress"], r["components"].sum(-1), atol=TOLERANCE, rtol=0)
    base = np.zeros(4)
    for t in range(len(split)):
        mod = np.where(active[:, t], r["reward"][:, t]+expected[:, t]-base, 0.)
        base += .1*mod
        np.testing.assert_allclose(r["modulator"][:, t], mod, atol=TOLERANCE, rtol=0)
        np.testing.assert_allclose(r["baseline"][:, t], base, atol=TOLERANCE, rtol=0)
    for j, live in enumerate(active):
        keys = ("obs", "action", "target", "prediction", "model", "progress", "exchange")
        obs, act, y, pred, w, progress, exchange = (r[k][j, live] for k in keys)
        err = check_prediction(obs, act, y, split[live], pred, w, progress, exchange)
        if not np.isfinite(err) or err > TOLERANCE:
            raise ValueError(f"Condition {j} failed the independent observer check: {err}")
