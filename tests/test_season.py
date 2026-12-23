"""Unit, invariance, hand-calculation, and reference tests for experiment 13 season modes."""
from __future__ import annotations

import os
import unittest

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)

from fluctlight.models import nutrient as nut
from fluctlight.nutrient_reference import check_batch

REQUIRED_KEYS = {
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
}
INT32_KEYS = {"action", "y", "x", "clipped", "here", "consumed"}
BOOL_KEYS = {"alive", "finite"}
MODES = ("full", "hold", "common")
COMMON_PAIRS = ((0, 6), (1, 7), (4, 8), (5, 9))
_DY = np.array([-1, 0, 1, 0, 0], dtype=np.int32)
_DX = np.array([0, 1, 0, -1, 0], dtype=np.int32)


def _to_np(res: dict) -> dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in res.items()}


def _run_single(
    labels: np.ndarray,
    noise: np.ndarray,
    nutrient: int,
    arm: str = "D",
    *,
    eval_weights: np.ndarray | None = None,
    season: tuple[int, bool, str] | None = None,
) -> dict[str, np.ndarray]:
    return _to_np(
        nut.rollout(
            labels,
            noise,
            nutrient,
            arm,
            eval_weights=eval_weights,
            season=season,
        )
    )


def _run_batch(
    labels_b: np.ndarray,
    noise_b: np.ndarray,
    nutrient: int,
    arm: str = "D",
    *,
    season: tuple[int, bool, str] | None = None,
) -> dict[str, np.ndarray]:
    l_j = jnp.asarray(labels_b, dtype=jnp.int32)
    n_j = jnp.asarray(noise_b, dtype=jnp.float32)
    fn = jax.jit(jax.vmap(lambda l, n: nut.rollout(l, n, nutrient, arm, season=season)))
    return _to_np(fn(l_j, n_j))


def _make_mixed_world(
    seed: int, steps: int, prob_a: float = 0.18, prob_b: float = 0.18
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    u = rng.random((16, 16))
    labels = np.where(u < prob_a, 1, np.where(u < prob_a + prob_b, 2, 0)).astype(np.int32)
    labels[8, 8] = 0
    noise = rng.gumbel(size=(steps, 5)).astype(np.float32)
    return labels, noise


def _make_boundary_world(steps: int = 12, pad_seed: int = 1301) -> tuple[np.ndarray, np.ndarray]:
    """Crafted 12-step forced trajectory spanning cut=4 (optionally padded to steps > 12).

    Forced actions (starting at (8, 8)):
      t=0: EAT (8,8)[orig=1]   t=4 (cut): LEFT (7,9)->(7,8) [here orig=1]
      t=1: RIGHT -> (8,9)      t=5: EAT (7,8)[orig=2]
      t=2: EAT (8,9)[orig=2]   t=6: RIGHT -> (7,9)
      t=3: UP -> (7,9)         t=7: EAT (7,9)[orig=1]
      t=8: DOWN -> (8,9)       t=9: EAT cleared (8,9)
      t=10: LEFT -> (8,8)      t=11: EAT cleared (8,8)
    """
    labels = np.zeros((16, 16), dtype=np.int32)
    labels[8, 8] = 1
    labels[8, 9] = 2
    labels[7, 9] = 1
    labels[7, 8] = 2
    labels[6, 8] = 1  # untouched remaining nutrient/non-nutrient marker

    forced = (4, 1, 4, 0, 3, 4, 1, 4, 2, 4, 3, 4)
    if steps < len(forced):
        raise ValueError("steps must be >= 12")
    noise = np.zeros((steps, 5), dtype=np.float32)
    for t, act in enumerate(forced):
        noise[t, act] = np.float32(50.0)
    if steps > len(forced):
        rng = np.random.default_rng(pad_seed)
        noise[len(forced) :] = rng.gumbel(size=(steps - len(forced), 5)).astype(np.float32)
    return labels, noise


def _softmax_f32(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted).astype(np.float32)
    return (exps / np.sum(exps)).astype(np.float32)


def _hand_rollout_d_season(
    labels0: np.ndarray,
    noise: np.ndarray,
    nutrient: int,
    cut: int,
    flip: bool,
    mode: str,
) -> dict[str, np.ndarray]:
    """Minimal pure-NumPy single-world float32 hand calculation for D with season."""
    f32 = np.float32
    zero = f32(0.0)
    one = f32(1.0)
    cost = f32(0.5625)
    steps = noise.shape[0]

    grid = labels0.astype(np.int32).copy()
    food = np.where(grid == nutrient, f32(3.0), zero).astype(f32)
    w = np.array(nut.BASE_WEIGHTS_10, dtype=f32)
    trace = np.zeros(10, dtype=f32)
    base = zero
    body = f32(6.0)
    reserve = f32(2.0)
    y, x = 8, 8

    out = {
        "p_eat": np.zeros(steps, dtype=f32),
        "reward": np.zeros(steps, dtype=f32),
        "modulator": np.zeros(steps, dtype=f32),
        "baseline": np.zeros(steps, dtype=f32),
        "trace_max": np.zeros(steps, dtype=f32),
        "weights": np.zeros((steps, 10), dtype=f32),
        "raw_weights": np.zeros((steps, 10), dtype=f32),
        "clipped": np.zeros(steps, dtype=np.int32),
    }

    for t in range(steps):
        if t == cut and flip:
            grid = np.where(grid == 1, 2, np.where(grid == 2, 1, grid)).astype(np.int32)

        h = max(zero, one - body / f32(10.0))
        s = min(one, max(zero, reserve / f32(10.0)))
        X = np.zeros((5, 10), dtype=f32)
        for a in range(4):
            ny, nx = y + int(_DY[a]), x + int(_DX[a])
            if 0 <= ny < 16 and 0 <= nx < 16:
                lab = int(grid[ny, nx])
                if lab == 1:
                    X[a, [0, 4, 5]] = [one, h, s]
                elif lab == 2:
                    X[a, [6, 8, 9]] = [one, h, s]
            else:
                X[a, 2] = one
        X[4, 3] = one
        here = int(grid[y, x])
        if here == 1:
            X[4, [1, 4, 5]] = [one, h, s]
        elif here == 2:
            X[4, [7, 8, 9]] = [one, h, s]

        logits = (X @ w).astype(f32)
        probs = _softmax_f32(logits)
        act = int(np.argmax(logits + noise[t]))

        if act < 4:
            ny, nx = y + int(_DY[act]), x + int(_DX[act])
            if 0 <= ny < 16 and 0 <= nx < 16:
                y, x = ny, nx
            eaten = zero
        else:
            eaten = food[y, x]
            food[y, x] = zero
            grid[y, x] = 0

        to_body = min(eaten, max(f32(10.0) - body, zero))
        b_eat = f32(body + to_body)
        s_eat = f32(reserve + (eaten - to_body))
        spent = min(f32(b_eat + s_eat), cost)
        after = f32(b_eat - spent)
        transfer = min(s_eat, max(f32(one - after), zero))
        new_body = f32(after + transfer)
        new_reserve = f32(s_eat - transfer)

        next_h = max(zero, one - new_body / f32(10.0))
        reward = f32(h * h - next_h * next_h)
        mod = f32(reward - base)
        base = f32(base + f32(0.1) * mod)

        onehot = np.zeros(5, dtype=f32)
        onehot[act] = one
        trace = (f32(0.8) * trace + X.T @ (onehot - probs)).astype(f32)

        if t >= cut and mode == "hold":
            raw_w = w.copy()
            w_new = w.copy()
            clipped = 0
        else:
            delta = ((f32(1.5) * mod) * trace).astype(f32)
            if t >= cut and mode == "common":
                delta_proj = delta.copy()
                for i, j in COMMON_PAIRS:
                    avg = f32(0.5) * f32(delta[i] + delta[j])
                    delta_proj[i] = avg
                    delta_proj[j] = avg
                delta = delta_proj
            raw_w = (w + delta).astype(f32)
            w_new = np.clip(raw_w, f32(-16.0), f32(16.0)).astype(f32)
            clipped = int(np.count_nonzero(w_new != raw_w))

        out["p_eat"][t] = probs[4]
        out["reward"][t] = reward
        out["modulator"][t] = mod
        out["baseline"][t] = base
        out["trace_max"][t] = np.max(np.abs(trace))
        out["weights"][t] = w_new
        out["raw_weights"][t] = raw_w
        out["clipped"][t] = clipped

        w = w_new
        body, reserve = new_body, new_reserve

    return out


class TestSeasonRollout(unittest.TestCase):
    def test_no_change_full_matches_default_and_schema(self):
        labels, noise = _make_mixed_world(1302, 8)
        for nutrient in (1, 2):
            base = _run_single(labels, noise, nutrient, "D")
            for cut in (1, 4, 7):
                res = _run_single(labels, noise, nutrient, "D", season=(cut, False, "full"))
                self.assertEqual(set(res.keys()), REQUIRED_KEYS)
                for key, arr in res.items():
                    np.testing.assert_array_equal(
                        arr, base[key], err_msg=f"nut={nutrient}/cut={cut}/{key}"
                    )

        for flip in (False, True):
            for mode in MODES:
                res = _run_single(labels, noise, 1, "D", season=(4, flip, mode))
                self.assertEqual(set(res.keys()), REQUIRED_KEYS)
                for key, arr in res.items():
                    expected_shape = (8, 10) if key in ("weights", "raw_weights") else (8,)
                    self.assertEqual(arr.shape, expected_shape, msg=f"{flip}/{mode}/{key}")
                    if key in INT32_KEYS:
                        self.assertEqual(arr.dtype, np.int32, msg=f"{flip}/{mode}/{key}")
                    elif key in BOOL_KEYS:
                        self.assertEqual(arr.dtype, np.bool_, msg=f"{flip}/{mode}/{key}")
                    else:
                        self.assertEqual(arr.dtype, np.float32, msg=f"{flip}/{mode}/{key}")

    def test_boundary_forced_actions_conservation_and_flip_once(self):
        labels, noise = _make_boundary_world(12)
        cut = 4
        expected_actions = [4, 1, 4, 0, 3, 4, 1, 4, 2, 4, 3, 4]
        expected_y = [8, 8, 8, 7, 7, 7, 7, 7, 8, 8, 8, 8]
        expected_x = [8, 9, 9, 9, 8, 8, 9, 9, 9, 9, 8, 8]

        for nutrient in (1, 2):
            default_res = _run_single(labels, noise, nutrient, "D")
            init_food = float(np.sum(labels == nutrient)) * 3.0
            init_energy = init_food + 8.0
            if nutrient == 1:
                exp_eaten = [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0]
                exp_food = [6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 3.0, 3.0, 3.0, 3.0, 3.0]
            else:
                exp_eaten = [0.0, 0.0, 3.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                exp_food = [6.0, 6.0, 3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

            for flip in (False, True):
                exp_here = (
                    [1, 0, 2, 0, 2, 1, 0, 2, 0, 0, 0, 0]
                    if flip
                    else [1, 0, 2, 0, 1, 2, 0, 1, 0, 0, 0, 0]
                )
                exp_consumed = (
                    [1, 0, 2, 0, 0, 1, 0, 2, 0, 0, 0, 0]
                    if flip
                    else [1, 0, 2, 0, 0, 2, 0, 1, 0, 0, 0, 0]
                )
                for mode in MODES:
                    res = _run_single(labels, noise, nutrient, "D", season=(cut, flip, mode))

                    # Pre-cut segment is strictly unchanged.
                    for key in REQUIRED_KEYS:
                        np.testing.assert_array_equal(
                            res[key][:cut],
                            default_res[key][:cut],
                            err_msg=f"pre-cut mismatch nut={nutrient}/flip={flip}/{mode}/{key}",
                        )

                    # Forced path, visible labels (flipped once at cut), and physical food.
                    np.testing.assert_array_equal(res["action"], expected_actions)
                    np.testing.assert_array_equal(res["y"], expected_y)
                    np.testing.assert_array_equal(res["x"], expected_x)
                    np.testing.assert_array_equal(res["here"], exp_here)
                    np.testing.assert_array_equal(res["consumed"], exp_consumed)
                    np.testing.assert_array_equal(res["eaten"], exp_eaten)
                    np.testing.assert_array_equal(res["food_total"], exp_food)
                    self.assertTrue(bool(np.all(res["alive"])))

                    # Previously eaten cells (8,9) at t=9 and (8,8) at t=11 stay absent.
                    np.testing.assert_array_equal(res["here"][[9, 11]], [0, 0])
                    np.testing.assert_array_equal(res["consumed"][[9, 11]], [0, 0])
                    np.testing.assert_array_equal(res["eaten"][[9, 11]], [0.0, 0.0])

                    # Exact physical energy conservation across the boundary.
                    cum_spent = np.cumsum(res["spent"].astype(np.float64))
                    cum_eaten = np.cumsum(res["eaten"].astype(np.float64))
                    total_energy = (
                        res["food_total"].astype(np.float64)
                        + res["body"].astype(np.float64)
                        + res["reserve"].astype(np.float64)
                        + cum_spent
                    )
                    np.testing.assert_allclose(total_energy, init_energy, atol=1e-5)
                    agent_energy = res["body"].astype(np.float64) + res["reserve"].astype(
                        np.float64
                    )
                    np.testing.assert_allclose(agent_energy, 8.0 + cum_eaten - cum_spent, atol=1e-5)

    def test_no_signal_in_first_action_across_modes(self):
        boundary_labels, boundary_noise = _make_boundary_world(12)
        stoch_labels, stoch_noise = _make_mixed_world(1303, 10, prob_a=0.25, prob_b=0.25)
        cut = 4
        pre_update_keys = (
            "p_eat",
            "action",
            "y",
            "x",
            "here",
            "consumed",
            "eaten",
            "body",
            "reserve",
            "food_total",
            "reward",
            "modulator",
            "baseline",
            "trace_max",
        )

        for name, labels, noise in (
            ("boundary", boundary_labels, boundary_noise),
            ("stoch", stoch_labels, stoch_noise),
        ):
            for flip in (False, True):
                runs = {
                    m: _run_single(labels, noise, 1, "D", season=(cut, flip, m)) for m in MODES
                }
                for m in ("hold", "common"):
                    for key in REQUIRED_KEYS:
                        np.testing.assert_array_equal(
                            runs[m][key][:cut],
                            runs["full"][key][:cut],
                            err_msg=f"{name}/flip={flip}/{m} pre-cut {key}",
                        )
                    # At t=cut, mode has not updated weights yet -> identical p_eat and action.
                    for key in pre_update_keys:
                        np.testing.assert_array_equal(
                            runs[m][key][cut],
                            runs["full"][key][cut],
                            err_msg=f"{name}/flip={flip}/{m} first-action leak in {key}",
                        )

                if name == "boundary":
                    # After t=cut update, weights diverge across all three modes,
                    # and p_eat diverges on the next step (t=cut+1).
                    self.assertFalse(
                        np.allclose(runs["full"]["weights"][cut], runs["hold"]["weights"][cut])
                    )
                    self.assertFalse(
                        np.allclose(runs["full"]["weights"][cut], runs["common"]["weights"][cut])
                    )
                    self.assertFalse(
                        np.allclose(runs["common"]["weights"][cut], runs["hold"]["weights"][cut])
                    )
                    p_next = {m: float(runs[m]["p_eat"][cut + 1]) for m in MODES}
                    self.assertNotAlmostEqual(p_next["full"], p_next["hold"], places=5)
                    self.assertNotAlmostEqual(p_next["full"], p_next["common"], places=5)
                    self.assertNotAlmostEqual(p_next["common"], p_next["hold"], places=5)

    def test_projected_vs_frozen_and_full_updates_hand_calc(self):
        labels, noise = _make_boundary_world(12)
        cut = 4
        init_w = np.array(nut.BASE_WEIGHTS_10, dtype=np.float32)

        for flip in (False, True):
            runs = {m: _run_single(labels, noise, 1, "D", season=(cut, flip, m)) for m in MODES}
            for mode in MODES:
                res = runs[mode]
                ref = _hand_rollout_d_season(labels, noise, 1, cut, flip, mode)
                for key in (
                    "p_eat",
                    "reward",
                    "modulator",
                    "baseline",
                    "trace_max",
                    "weights",
                    "raw_weights",
                ):
                    np.testing.assert_allclose(
                        res[key], ref[key], atol=1e-5, err_msg=f"flip={flip}/{mode}/{key}"
                    )
                np.testing.assert_array_equal(res["clipped"], ref["clipped"])

            # Hold freezes weights at cut-1 (preserves learned weights), keeps trace/baseline live.
            res_hold = runs["hold"]
            w_pre = res_hold["weights"][cut - 1]
            self.assertFalse(np.array_equal(w_pre, init_w))
            np.testing.assert_array_equal(res_hold["weights"][cut:], np.tile(w_pre, (12 - cut, 1)))
            np.testing.assert_array_equal(
                res_hold["raw_weights"][cut:], np.tile(w_pre, (12 - cut, 1))
            )
            np.testing.assert_array_equal(res_hold["clipped"][cut:], 0)
            self.assertGreater(
                float(np.max(np.abs(res_hold["baseline"][cut:] - res_hold["baseline"][cut - 1]))),
                1e-4,
            )
            self.assertGreater(
                float(
                    np.max(np.abs(res_hold["trace_max"][cut:] - res_hold["trace_max"][cut - 1]))
                ),
                1e-4,
            )

            # Common projects each pair delta to pair mean, preserves pair gap, leaves 2,3 intact.
            res_full = runs["full"]
            res_common = runs["common"]
            d_full_cut = res_full["raw_weights"][cut] - res_full["weights"][cut - 1]
            d_common_cut = res_common["raw_weights"][cut] - res_common["weights"][cut - 1]
            for i, j in COMMON_PAIRS:
                expected_avg = np.float32(0.5) * np.float32(d_full_cut[i] + d_full_cut[j])
                self.assertAlmostEqual(float(d_common_cut[i]), float(expected_avg), places=5)
                self.assertAlmostEqual(float(d_common_cut[j]), float(expected_avg), places=5)
            for k in (2, 3):
                self.assertAlmostEqual(float(d_common_cut[k]), float(d_full_cut[k]), places=6)

            for t in range(cut, 12):
                step_delta = res_common["raw_weights"][t] - res_common["weights"][t - 1]
                for i, j in COMMON_PAIRS:
                    self.assertAlmostEqual(float(step_delta[i]), float(step_delta[j]), places=6)
                    gap_t = float(res_common["weights"][t, i] - res_common["weights"][t, j])
                    gap_pre = float(
                        res_common["weights"][cut - 1, i] - res_common["weights"][cut - 1, j]
                    )
                    self.assertAlmostEqual(gap_t, gap_pre, places=5)

        # Wall-contact step at cut=9 confirms indices 2 (wall) and 3 (eat) are nonzero and
        # unprojected in common mode.
        wall_labels = np.zeros((16, 16), dtype=np.int32)
        wall_labels[7, 8] = 1
        wall_noise = np.zeros((10, 5), dtype=np.float32)
        wall_noise[:, 0] = np.float32(50.0)  # UP to (0, 8) and push wall at t=9
        wall_noise[1, 0] = np.float32(0.0)
        wall_noise[1, 4] = np.float32(50.0)  # EAT at (7, 8)
        r_full = _run_single(wall_labels, wall_noise, 1, "D", season=(9, True, "full"))
        r_common = _run_single(wall_labels, wall_noise, 1, "D", season=(9, True, "common"))
        r_hold = _run_single(wall_labels, wall_noise, 1, "D", season=(9, True, "hold"))
        df9 = r_full["raw_weights"][9] - r_full["weights"][8]
        dc9 = r_common["raw_weights"][9] - r_common["weights"][8]
        dh9 = r_hold["raw_weights"][9] - r_hold["weights"][8]
        for k in (2, 3):
            self.assertGreater(abs(float(df9[k])), 1e-3)
            self.assertAlmostEqual(float(dc9[k]), float(df9[k]), places=6)
            self.assertEqual(float(dh9[k]), 0.0)

    def test_invalid_season_args(self):
        labels, noise = _make_mixed_world(1304, 6)
        valid_season = (3, True, "full")
        ew10 = np.array(nut.BASE_WEIGHTS_10, dtype=np.float32)

        res_d = _run_batch(labels[None], noise[None], 1, "D")
        res_f = _run_batch(labels[None], noise[None], 1, "F")
        res_s = _run_batch(labels[None], noise[None], 1, "S")
        res_ev = {
            k: v[None, ...]
            for k, v in _run_single(labels, noise, 1, "D", eval_weights=ew10).items()
        }

        # Season is only allowed for arm="D" without eval_weights.
        for bad_arm, ref_res in (("F", res_f), ("S", res_s)):
            with self.assertRaises(ValueError):
                nut.rollout(labels, noise, 1, bad_arm, season=valid_season)
            with self.assertRaises(ValueError):
                check_batch(labels[None], noise[None], 1, bad_arm, ref_res, season=valid_season)

        with self.assertRaises(ValueError):
            nut.rollout(labels, noise, 1, "D", eval_weights=ew10, season=valid_season)
        with self.assertRaises(ValueError):
            check_batch(
                labels[None],
                noise[None],
                1,
                "D",
                res_ev,
                eval_weights=ew10[None],
                season=valid_season,
            )

        bad_seasons = [
            [3, True, "full"],
            (3, True),
            (3, True, "full", 0),
            "full",
            3,
            (0, True, "full"),
            (-1, True, "full"),
            (6, True, "full"),
            (7, True, "full"),
            (True, True, "full"),
            (False, True, "full"),
            (3.0, True, "full"),
            ("3", True, "full"),
            (None, True, "full"),
            (3, 1, "full"),
            (3, 0, "full"),
            (3, "True", "full"),
            (3, None, "full"),
            (3, True, ""),
            (3, True, "freeze"),
            (3, True, "FULL"),
            (3, True, "none"),
            (3, True, 0),
            (3, True, None),
        ]
        for bad in bad_seasons:
            with self.assertRaises(ValueError, msg=f"rollout accepted {bad!r}"):
                nut.rollout(labels, noise, 1, "D", season=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError, msg=f"check_batch accepted {bad!r}"):
                check_batch(labels[None], noise[None], 1, "D", res_d, season=bad)  # type: ignore[arg-type]

        # T=1 has no valid cut with 1 <= cut < T.
        n1 = noise[:1]
        res_d1 = _run_batch(labels[None], n1[None], 1, "D")
        for bad_cut in (0, 1):
            with self.assertRaises(ValueError):
                nut.rollout(labels, n1, 1, "D", season=(bad_cut, False, "full"))
            with self.assertRaises(ValueError):
                check_batch(
                    labels[None], n1[None], 1, "D", res_d1, season=(bad_cut, False, "full")
                )


class TestSeasonReference(unittest.TestCase):
    def test_check_batch_success_and_corruption_rejection(self):
        # 4 diverse worlds (T=20): empty starvation (dies t=14), dense, sparse, crafted boundary.
        l0 = np.zeros((16, 16), dtype=np.int32)
        n0 = np.random.default_rng(1310).gumbel(size=(20, 5)).astype(np.float32)
        l1, n1 = _make_mixed_world(1311, 20, prob_a=0.20, prob_b=0.20)
        l2, n2 = _make_mixed_world(1312, 20, prob_a=0.10, prob_b=0.10)
        l3, n3 = _make_boundary_world(20, pad_seed=1313)

        labels_b = np.stack([l0, l1, l2, l3], axis=0)
        noise_b = np.stack([n0, n1, n2, n3], axis=0)
        cut = 4

        cached: dict[tuple[int, bool, str], dict[str, np.ndarray]] = {}
        for nutrient in (1, 2):
            for flip in (False, True):
                for mode in MODES:
                    season = (cut, flip, mode)
                    res = _run_batch(labels_b, noise_b, nutrient, "D", season=season)
                    err = check_batch(labels_b, noise_b, nutrient, "D", res, season=season)
                    self.assertLessEqual(err, 5e-5, msg=f"nut={nutrient}/{season}")
                    if nutrient == 1:
                        cached[(cut, flip, mode)] = res

        # Cut after world 0 dies (t=14 < cut=16) still verifies cleanly.
        for mode in MODES:
            season_late = (16, True, mode)
            res_late = _run_batch(labels_b, noise_b, 1, "D", season=season_late)
            err = check_batch(labels_b, noise_b, 1, "D", res_late, season=season_late)
            self.assertLessEqual(err, 5e-5, msg=f"late {season_late}")

        res_full_flip = cached[(cut, True, "full")]
        res_hold_flip = cached[(cut, True, "hold")]
        res_common_flip = cached[(cut, True, "common")]

        # Cross-season mismatches must be rejected.
        for wrong_season, res_obj in (
            (None, res_full_flip),
            ((cut, False, "full"), res_full_flip),
            ((cut + 1, True, "full"), res_full_flip),
            ((cut, True, "full"), res_hold_flip),
            ((cut, True, "full"), res_common_flip),
            ((cut, True, "hold"), res_common_flip),
        ):
            with self.assertRaises(AssertionError, msg=f"accepted wrong season {wrong_season!r}"):
                check_batch(labels_b, noise_b, 1, "D", res_obj, season=wrong_season)

        # Post-cut visible-label & physical-conservation corruptions on world 3 (alive all 20 steps).
        bad_here = {k: v.copy() for k, v in res_full_flip.items()}
        bad_here["here"][3, 4] = np.int32(1)  # unflipped value
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "D", bad_here, season=(cut, True, "full"))

        bad_consumed = {k: v.copy() for k, v in res_full_flip.items()}
        bad_consumed["consumed"][3, 5] = np.int32(2)  # unflipped value
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "D", bad_consumed, season=(cut, True, "full"))

        bad_eaten = {k: v.copy() for k, v in res_full_flip.items()}
        bad_eaten["eaten"][3, 5] = np.float32(3.0)  # physical non-nutrient falsely given food
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "D", bad_eaten, season=(cut, True, "full"))

        bad_food = {k: v.copy() for k, v in res_full_flip.items()}
        bad_food["food_total"][3, 4] = bad_food["food_total"][3, 4] + np.float32(3.0)
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "D", bad_food, season=(cut, True, "full"))

        # Hold corruptions: post-cut weight mutation, raw_weights mutation, baseline/trace tampering.
        for field in ("weights", "raw_weights", "baseline", "trace_max"):
            tampered = {k: v.copy() for k, v in res_hold_flip.items()}
            tampered[field][3, 4] = tampered[field][3, 4] + np.float32(1e-3)
            with self.assertRaises(AssertionError, msg=f"hold {field}"):
                check_batch(labels_b, noise_b, 1, "D", tampered, season=(cut, True, "hold"))

        # Common corruptions: breaking pair projection on entry 0, or tampering unprojected entry 3.
        for idx in (0, 3):
            tampered = {k: v.copy() for k, v in res_common_flip.items()}
            tampered["weights"][3, 4, idx] = tampered["weights"][3, 4, idx] + np.float32(1e-3)
            tampered["raw_weights"][3, 4, idx] = (
                tampered["raw_weights"][3, 4, idx] + np.float32(1e-3)
            )
            with self.assertRaises(AssertionError, msg=f"common w[{idx}]"):
                check_batch(labels_b, noise_b, 1, "D", tampered, season=(cut, True, "common"))


if __name__ == "__main__":
    unittest.main()
