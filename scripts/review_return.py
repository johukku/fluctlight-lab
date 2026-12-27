"""Post-hoc review of Exp 27. Read the archive only. No new choices, seeds or training runs."""

import argparse
import json
from math import comb, expm1, log
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "docs/results/return/confirm"
DIR = np.array([[-1, 0], [0, 1], [1, 0], [0, -1], [0, 0]])
OFFSETS = np.indices((3, 3)).reshape(2, 9).T - 1


def stats(x):
    a = np.asarray(x, float)
    return {
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)),
        "pos": int((a > 0).sum()),
        "tie": int((a == 0).sum()),
        "neg": int((a < 0).sum()),
    }


def mean_bounds(d):
    """Invert the two nonnegative product tests. Use all twelve windows as a safe bound."""

    def upper(v):
        if np.max(v) == 12:
            return 12.0
        return -12 * expm1((log(0.025) + np.log1p(-v / 12).sum()) / len(v))

    return [-upper(-d), upper(d)]


def read(dry):
    files = sorted((ROOT / "records").glob("*.npz"))
    rows = []
    for f in files[:1] if dry else files:
        with np.load(f, allow_pickle=False) as r:
            z = {
                k: r[k]
                for k in (
                    "alive",
                    "seed",
                    "food",
                    "split",
                    "action",
                    "y",
                    "x",
                    "eaten",
                    "body",
                    "reserve",
                    "body_gain",
                    "food_gain",
                    "wall_gain",
                    "delivered",
                )
            }
            rows.append(z)
    z = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    if not dry:
        np.testing.assert_array_equal(z["alive"][:, :, :14], True)
        np.testing.assert_array_equal(z["seed"], np.arange(312000000, 312004096))
    return z


def replay(z, steps):
    """Reconstruct pre-action food and the two internal outputs in the all arm on recorded inputs."""
    a = z["action"][:, :2, :steps].astype(int)
    n = len(a)
    i = np.arange(n)
    grid = z["food"].astype(float).copy()
    pos = np.full((n, 2), 8)
    before = np.tile([0.6, 0.2], (n, 1))
    weights = np.zeros((n, 5, 21, 2))
    inputs = np.zeros((n, steps, 21))
    levels = np.zeros((n, steps, 2))
    targets = np.zeros_like(levels)
    flags = np.zeros((n, 2, steps), int)
    same = np.ones(n, bool)
    pieces = np.zeros((n, 2))
    held = z["split"][:, :steps]
    # Both arms have the same grid up to their first divergence. Keep off separately thereafter.
    other = grid.copy()
    for t in range(steps):
        act = a[:, 1, t]
        r, c = (pos[:, None] + OFFSETS).transpose(2, 0, 1)
        wall = (r < 0) | (c < 0) | (r >= 16) | (c >= 16)
        food = np.where(wall, 0.0, grid[i[:, None], r.clip(0, 15), c.clip(0, 15)] / 3)
        obs = np.column_stack([np.ones(n), food, wall, before])
        u = obs / np.linalg.norm(obs, axis=1, keepdims=True)
        inputs[:, t] = u
        levels[:, t] = before
        target = np.stack([z[k][:, 1, t] for k in ("body", "reserve")], axis=1).astype(float) / 10
        targets[:, t] = target
        for j, board in enumerate((other, grid)):
            y, x = z["y"][:, j, t], z["x"][:, j, t]
            flags[:, j, t] = board[i, y, x] > 0
            np.testing.assert_array_equal(board[i, y, x] * (a[:, j, t] == 4), z["eaten"][:, j, t])
            board[i, y, x] -= z["eaten"][:, j, t]
        pos = (pos + DIR[act]).clip(0, 15)
        np.testing.assert_array_equal(pos, np.stack([z[k][:, 1, t] for k in ("y", "x")], axis=1))
        same &= a[:, 0, t] == act
        np.testing.assert_array_equal(other[same], grid[same])
        old = weights[i, act]
        train = ~held[:, t]
        err = target - np.einsum("ni,nij->nj", u, old)
        change = 0.4 * u[:, :, None] * err[:, None, :] * train[:, None, None]
        weights[i, act] += change
        use = held[:, :t] & (a[:, 1, :t] == act[:, None])
        den = 20 * np.maximum(1, held[:, :t].sum(1))
        pred = inputs[:, :t] @ old
        shift = inputs[:, :t] @ change
        # e = (pre - prediction) + (post - pre). Expand old e^2 minus new e^2.
        level = (2 * (levels[:, :t] - pred) - shift) * shift
        motion = 2 * (targets[:, :t] - levels[:, :t]) * shift
        gain = np.column_stack([(v * use[:, :, None]).sum((1, 2)) / den for v in (level, motion)])
        np.testing.assert_allclose(gain.sum(1), z["body_gain"][:, 1, t], atol=5e-8, rtol=0)
        pieces += gain
        before = target
    pred = np.einsum("nti,ntij->ntj", inputs, weights[i[:, None], a[:, 1]])

    # Independent algebraic check: sum scalar input similarities, without forming the weights.
    similarity = (inputs @ inputs.transpose(0, 2, 1)) * (a[:, 1, :, None] == a[:, 1, None, :])
    direct = np.zeros_like(targets)
    for t in range(steps):
        error = (targets[:, t] - direct[:, t]) * ~held[:, t, None]
        direct += 0.4 * similarity[:, :, t, None] * error[:, None]
    np.testing.assert_allclose(pred, direct, atol=1e-13, rtol=0)

    # Equal weight per world, then average over held transitions and both outputs.
    def mse(estimate):
        return (((estimate - targets) ** 2).mean(2) * held).sum(1) / np.maximum(1, held.sum(1))

    return flags, pieces, mse(pred), mse(levels)


def report(z):
    a = z["action"][:, :2, :14]
    n = len(a)
    i = np.arange(n)
    flags, pieces, final, copy = replay(z, 14)
    split = a[:, 0] != a[:, 1]
    first = np.where(split.any(1), split.argmax(1), 14)
    j = i[first < 14]
    actions = a[j, :, first[j]]
    eat = (actions == 4).any(1)
    food = flags[j, :, first[j]]
    pos = np.stack([z[k][:, :2, :14] for k in ("y", "x")], axis=3)
    pos = np.concatenate([np.full((n, 2, 1, 2), 8), pos], axis=2)
    np.testing.assert_array_equal(pos[:, :, 1:], (pos[:, :, :-1] + DIR[a]).clip(0, 15))
    aba = (pos[:, :, :-3] == pos[:, :, 2:-1]).all(3) & (pos[:, :, :-3] != pos[:, :, 1:-2]).any(3)
    abab = aba & (pos[:, :, 1:-2] == pos[:, :, 3:]).all(3)
    common = first[:, None, None] >= np.arange(2, 14)
    np.testing.assert_array_equal((aba & common)[:, 0], (aba & common)[:, 1])
    counts = abab.sum(2)
    with np.load(ROOT / "units.npz", allow_pickle=False) as u:
        np.testing.assert_array_equal(counts, u["counts"][:, :2])
        np.testing.assert_array_equal(aba.sum(2), u["opportunities"][:, :2])
    d = counts[:, 1] - counts[:, 0]
    np.testing.assert_array_equal(abab[:, 0, 0], abab[:, 1, 0])
    gain = z["delivered"][:, 1, :14].sum(1, dtype=float)
    visual = sum(z[k][:, 1, :14].sum(1, dtype=float) for k in ("food_gain", "wall_gain"))
    np.testing.assert_allclose(gain, visual + pieces.sum(1), atol=1e-7, rtol=0)
    q = 0.0201 / 12
    rare = sum(comb(n, k) * q**k * (1 - q) ** (n - k) for k in (1, 2))
    # A bounded-law illustration, not a world generator. Exact conditional bootstrap quantiles.
    p = 0.0201 / 11
    sparse = sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in (1, 2, 3))
    cdf = sum(comb(n, k) * (3 / n) ** k * (1 - 3 / n) ** (n - k) for k in range(8))
    delta_aba = aba[:, 1].sum(1) - aba[:, 0].sum(1)
    ix = int(np.flatnonzero(z["seed"] == 312003276)[0])
    out = {
        "worlds": n,
        "first_by_step": np.bincount(first, minlength=15).tolist(),
        "eat_move": int(eat.sum()),
        "move_different_food": int((~eat & (food[:, 0] != food[:, 1])).sum()),
        "d": stats(d),
        "bounds": mean_bounds(d),
        "rare_one_or_two": rare,
        "sparse_11_one_to_three": sparse,
        "cdf_at_seven_for_three": cdf,
        "signed_opportunity_change": stats(delta_aba),
        "opportunities_net_increases": int(delta_aba[delta_aba > 0].sum()),
        "opportunities_net_decreases": int(delta_aba[delta_aba < 0].sum()),
        "off_food_00_01_10_11": np.bincount(
            (flags[:, 0, 1:-1] * 2 + flags[:, 0, 2:])[abab[:, 0]], minlength=4
        ).tolist(),
        "positive": int((gain > 0).sum()),
        "nonpositive_visual": int(((gain > 0) & (visual <= 0)).sum()),
        "level": stats(pieces[:, 0]),
        "motion": stats(pieces[:, 1]),
        "internal": stats(pieces.sum(1)),
        "pred_mse": stats(final),
        "copy_mse": stats(copy),
        "mse_gap": stats(final - copy),
        "extreme": {
            "seed": int(z["seed"][ix]),
            "action_10": a[ix, :, 9].tolist(),
            "yx_9_10": pos[ix, :, 9:11].tolist(),
            "eaten": z["eaten"][ix, :2, 9].tolist(),
        },
    }
    for name, mask in (("same_history", common), ("after_divergence", ~common)):
        out[name] = {
            "aba": (aba & mask).sum((0, 2)).tolist(),
            "abab": (abab & mask).sum((0, 2)).tolist(),
            "difference": stats(((abab[:, 1].astype(int) - abab[:, 0]) * mask[:, 0]).sum(1)),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    data = read(args.dry_run)
    if args.dry_run:
        print("2 recorded steps, pre-action food flags", replay(data, 2)[0].shape, "peak VRAM 0 MiB (CPU)")
    else:
        print(json.dumps(report(data), indent=2, allow_nan=False))
