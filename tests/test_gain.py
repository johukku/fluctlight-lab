"""Unit, regression, hand-calculation, reference, and statistics tests for experiment 11."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = str(ROOT / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import exp11_gain
from fluctlight.forager_reference import check_numpy
from fluctlight.gain import (
    BOOT_CHUNK,
    BOOT_RESAMPLES,
    BOOT_SEED,
    CONDITION_SPECS,
    GAIN_LABELS,
    GAIN_WEIGHT_CLIP,
    GAINS,
    PILOT_N,
    check_unique_inputs,
    choose_confirm_n,
    compare,
    init_weights_for_gain,
    last_valid_indices,
    make_seeds,
    probe_fixed_observations,
    summarize_condition,
    summarize_cumulative_diffs,
)
from fluctlight.gain_plot import plot_gain_comparison, plot_gain_mechanics
from fluctlight.gain_reference import check_numpy_gain, check_numpy_gain_batch
from fluctlight.models import forager as f

LEGACY_KEYS = {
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
    "seen_adj",
    "accessible",
    "p_eat",
    "aligned",
    "probe",
    "weights",
}


def _make_world(seed: int, steps: int, food_prob: float = 0.20) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    food = ((rng.random((16, 16)) < food_prob) * 3).astype(np.float32)
    food[8, 8] = 0.0
    noise = rng.gumbel(size=(steps, 5)).astype(np.float32)
    return food, noise


def _softmax_f32(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted).astype(np.float32)
    return (exps / np.sum(exps)).astype(np.float32)


def _hand_step_forager(
    food: np.ndarray,
    noise: np.ndarray,
    *,
    gain: float,
    learn: bool,
    weight_clip: float | None,
) -> dict[str, np.ndarray]:
    """Minimal pure-NumPy step-by-step calculation for short hand-checked trajectories."""
    f32 = np.float32
    grid = np.array(food, dtype=f32, copy=True)
    T = noise.shape[0]
    y, x = 8, 8
    body = f32(6.0)
    reserve = f32(2.0)
    w = init_weights_for_gain(gain).copy()
    e = np.zeros(6, dtype=f32)
    baseline = f32(0.0)
    alive = True

    actions = np.empty(T, dtype=np.int32)
    rewards = np.empty(T, dtype=f32)
    mods = np.empty(T, dtype=f32)
    baselines = np.empty(T, dtype=f32)
    weights_hist = np.empty((T, 6), dtype=f32)
    raw_hist = np.empty((T, 6), dtype=f32)
    clipped_hist = np.empty(T, dtype=np.int32)
    p_eat_hist = np.empty(T, dtype=f32)
    dirs = ((-1, 0), (0, 1), (1, 0), (0, -1))

    for t in range(T):
        if not alive:
            actions[t] = -1
            rewards[t] = f32(0.0)
            mods[t] = f32(0.0)
            baselines[t] = baseline
            weights_hist[t] = w
            raw_hist[t] = w
            clipped_hist[t] = 0
            p_eat_hist[t] = f32(0.0)
            continue

        h = max(f32(0.0), f32(1.0) - body / f32(10.0))
        s = min(f32(1.0), max(f32(0.0), reserve / f32(10.0)))
        X = np.zeros((5, 6), dtype=f32)
        for a, (dy, dx) in enumerate(dirs):
            ny, nx = y + dy, x + dx
            if 0 <= ny < 16 and 0 <= nx < 16:
                m = grid[ny, nx] / f32(3.0)
                X[a] = [m, f32(0.0), f32(0.0), f32(0.0), h * m, s * m]
            else:
                X[a, 2] = f32(1.0)
        c = grid[y, x] / f32(3.0)
        X[4] = [f32(0.0), c, f32(0.0), f32(1.0), h * c, s * c]

        logits = (X @ w).astype(f32)
        probs = _softmax_f32(logits)
        act = int(np.argmax(logits + np.asarray(noise[t], dtype=f32)))

        if act < 4:
            dy, dx = dirs[act]
            ny, nx = y + dy, x + dx
            if 0 <= ny < 16 and 0 <= nx < 16:
                y, x = ny, nx
            eaten = f32(0.0)
        else:
            eaten = grid[y, x]
            grid[y, x] = f32(0.0)
            to_body = min(eaten, max(f32(10.0) - body, f32(0.0)))
            body = f32(body + to_body)
            reserve = f32(reserve + (eaten - to_body))

        total = f32(body + reserve)
        spent = min(total, f32(0.5625))
        after = f32(body - spent)
        transfer = min(reserve, max(f32(1.0) - after, f32(0.0)))
        if total <= f32(0.5625):
            body = f32(0.0)
            reserve = f32(0.0)
            alive = False
        else:
            body = f32(after + transfer)
            reserve = f32(reserve - transfer)

        next_h = max(f32(0.0), f32(1.0) - body / f32(10.0))
        reward = f32(h * h - next_h * next_h)
        mod = f32(reward - baseline)
        baseline = f32(baseline + f32(0.1) * mod)

        onehot = np.zeros(5, dtype=f32)
        onehot[act] = f32(1.0)
        e = (f32(0.8) * e + X.T @ (onehot - probs)).astype(f32)
        if learn:
            raw_w = (w + (f32(1.5) * mod) * e).astype(f32)
            if weight_clip is None:
                w_new = raw_w
            else:
                lim = f32(weight_clip)
                w_new = np.clip(raw_w, -lim, lim).astype(f32)
        else:
            raw_w = w.copy()
            w_new = w.copy()

        clipped_hist[t] = int(np.count_nonzero(w_new != raw_w))
        w = w_new
        actions[t] = act
        rewards[t] = reward
        mods[t] = mod
        baselines[t] = baseline
        weights_hist[t] = w
        raw_hist[t] = raw_w
        p_eat_hist[t] = probs[4]

    return {
        "action": actions,
        "reward": rewards,
        "modulator": mods,
        "baseline": baselines,
        "weights": weights_hist,
        "raw_weights": raw_hist,
        "clipped": clipped_hist,
        "p_eat": p_eat_hist,
    }


class TestGainModelAndRegression(unittest.TestCase):
    def test_legacy_api_defaults_and_negative_checks_preserved(self):
        self.assertEqual(f.WEIGHT_CLIP, 4.0)
        self.assertEqual(f.GAIN_WEIGHT_CLIP, 16.0)

        food, noise = _make_world(42, 10)
        out_reflex = f.rollout(food, noise, "reflex")
        out_learn = f.rollout(food, noise, "learn")
        self.assertEqual(set(out_reflex.keys()), LEGACY_KEYS)
        self.assertEqual(set(out_learn.keys()), LEGACY_KEYS)
        self.assertNotIn("raw_weights", out_learn)

        # Legacy rollout must still reject rescaling learn and invalid eval_weights combinations.
        with self.assertRaises(ValueError):
            f.rollout(food, noise, "learn", reflex_scale=2.0)
        with self.assertRaises(ValueError):
            f.rollout(food, noise, "reflex", reflex_scale=2.0, eval_weights=np.zeros(6, dtype=np.float32))

        # Legacy learn must still clip at ±4.
        wall_food = np.zeros((16, 16), dtype=np.float32)
        wall_food[1, 8] = 3.0
        wall_noise = np.zeros((22, 5), dtype=np.float32)
        wall_noise[:, 0] = 20.0
        wall_noise[7, 0] = 0.0
        wall_noise[7, 4] = 20.0
        legacy_c = {k: np.asarray(v) for k, v in f.rollout(wall_food, wall_noise, "learn").items()}
        self.assertGreater(int(legacy_c["clipped"].sum()), 0)
        self.assertTrue(np.all(np.abs(legacy_c["weights"]) <= 4.0))
        self.assertLessEqual(check_numpy(wall_food, wall_noise, legacy_c, True, False), 5e-5)

        # Explicit gain pathway must reject invalid gain / learn / clip / shape arguments.
        for bad_gain in (0.0, -1.0, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                f.rollout_gain(food, noise, gain=bad_gain, learn=True)
        for bad_clip in (0.0, -4.0, float("nan"), float("inf"), False):
            with self.assertRaises(ValueError):
                f.rollout_gain(food, noise, gain=1.0, learn=True, weight_clip=bad_clip)
        with self.assertRaises(ValueError):
            f.rollout_gain(food, noise, gain=1.0, learn=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            f.rollout_gain(np.zeros((8, 8), dtype=np.float32), noise, gain=1.0, learn=True)
        with self.assertRaises(ValueError):
            f.rollout_gain(food, np.zeros((10, 4), dtype=np.float32), gain=1.0, learn=True)

    def test_exp07_saved_inputs_regression(self):
        feedback_dir = ROOT / "docs/results/feedback"
        inputs_path = feedback_dir / "inputs.npz"
        traces_path = feedback_dir / "traces.npz"
        self.assertTrue(inputs_path.exists(), "Saved exp07 inputs.npz missing")
        self.assertTrue(traces_path.exists(), "Saved exp07 traces.npz missing")

        with np.load(inputs_path) as inp:
            foods = np.asarray(inp["foods"], dtype=np.float32)
            noises = np.asarray(inp["noises"], dtype=np.float32)
        self.assertEqual(foods.shape, (1024, 16, 16))
        self.assertEqual(noises.shape, (1024, 96, 5))

        # Match the archived 07 vmap shape. Even the original code can change
        # float32 reductions when XLA compiles a different leading dimension.
        def replay(gain, learn):
            return exp11_gain.run_gain_batched(
                foods, noises, gain=gain, learn=learn, weight_clip=16.0, chunk_size=1024
            )

        res_f1 = replay(1.0, False)
        res_f4 = replay(4.0, False)
        res_l1 = replay(1.0, True)

        with np.load(traces_path) as tr:
            self.assertEqual(int(np.asarray(tr["C_clipped"], dtype=np.int64).sum()), 0)
            for key in LEGACY_KEYS:
                np.testing.assert_array_equal(res_f1[key], tr[f"A_{key}"], err_msg=f"F(1)!=07 A on {key}")
                np.testing.assert_array_equal(res_f4[key], tr[f"B_{key}"], err_msg=f"F(4)!=07 B on {key}")
                np.testing.assert_array_equal(res_l1[key], tr[f"C_{key}"], err_msg=f"L(1)!=07 C on {key}")

    def test_new_map_clip4_boundary_comparison_and_logging(self):
        # Map 0: ordinary map (does not hit ±4 in 22 steps); Map 1: engineered to hit -4 on w[2].
        food0, noise0 = _make_world(501, 22)
        food1 = np.zeros((16, 16), dtype=np.float32)
        food1[1, 8] = 3.0
        noise1 = np.zeros((22, 5), dtype=np.float32)
        noise1[:, 0] = 20.0
        noise1[7, 0] = 0.0
        noise1[7, 4] = 20.0

        foods = np.stack([food0, food1], axis=0)
        noises = np.stack([noise0, noise1], axis=0)

        results = {}
        for name, _label, gain, learn in CONDITION_SPECS:
            results[name] = exp11_gain.run_gain_batched(
                foods, noises, gain=gain, learn=learn, weight_clip=GAIN_WEIGHT_CLIP
            )

        reg = exp11_gain.check_regressions(results, foods, noises)
        self.assertTrue(reg["F_1_matches_orig_reflex"])
        self.assertTrue(reg["F_4_matches_orig_reflex_4x"])
        self.assertTrue(reg["L_1_matches_orig_C_before_clip4"])
        self.assertTrue(reg["initial_step_F_eq_L_all_gains"])
        self.assertGreaterEqual(reg["orig_C_clip4_worlds"], 1)
        self.assertIn(1, reg["hit_map_indices"])
        self.assertGreater(reg["orig_C_clip4_total"], 0)
        self.assertGreaterEqual(reg["diff_worlds_vs_orig_C"], 1)
        self.assertGreater(reg["diff_steps_vs_orig_C"], 0)
        self.assertEqual(len(reg["first_clip4_steps_1based"]), reg["orig_C_clip4_worlds"])
        self.assertEqual(reg["first_diff_steps_1based"], reg["first_clip4_steps_1based"])

        # On map 1, L_1 (±16) must exceed 4 in magnitude on w[2] without clipping at ±16.
        self.assertLess(float(np.min(results["L_1"]["weights"][1, :, 2])), -4.0)
        self.assertEqual(int(results["L_1"]["clipped"][1].sum()), 0)

    def test_hand_calculation_gains_unclipped_and_no_clip4(self):
        food = np.zeros((16, 16), dtype=np.float32)
        food[8, 9] = 3.0
        noise = np.zeros((3, 5), dtype=np.float32)

        for gain in (0.25, 1.0, 2.0, 4.0):
            # Fixed condition keeps exact initial gv across all steps.
            res_f = {
                k: np.asarray(v)
                for k, v in f.rollout_gain(food, noise, gain=gain, learn=False, weight_clip=16.0).items()
            }
            w0 = init_weights_for_gain(gain)
            np.testing.assert_array_equal(res_f["weights"], np.broadcast_to(w0, (3, 6)))
            np.testing.assert_array_equal(res_f["raw_weights"], np.broadcast_to(w0, (3, 6)))
            np.testing.assert_array_equal(res_f["clipped"], 0)
            np.testing.assert_array_equal(res_f["delta_max"], 0.0)

            # Learning condition with ±16 clip and with no clip (weight_clip=None).
            res_l16 = {
                k: np.asarray(v)
                for k, v in f.rollout_gain(food, noise, gain=gain, learn=True, weight_clip=16.0).items()
            }
            res_lun = {
                k: np.asarray(v)
                for k, v in f.rollout_gain(food, noise, gain=gain, learn=True, weight_clip=None).items()
            }
            ref = _hand_step_forager(food, noise, gain=gain, learn=True, weight_clip=None)

            for res in (res_l16, res_lun):
                np.testing.assert_array_equal(res["action"], ref["action"])
                np.testing.assert_allclose(res["p_eat"], ref["p_eat"], atol=1e-5)
                np.testing.assert_allclose(res["reward"], ref["reward"], atol=1e-5)
                np.testing.assert_allclose(res["modulator"], ref["modulator"], atol=1e-5)
                np.testing.assert_allclose(res["baseline"], ref["baseline"], atol=1e-5)
                np.testing.assert_allclose(res["weights"], ref["weights"], atol=1e-5)
                np.testing.assert_allclose(res["raw_weights"], ref["raw_weights"], atol=1e-5)
                np.testing.assert_array_equal(res["clipped"], 0)
                # Confirm L uses pre-update baseline: mod_t = reward_t - baseline_{t-1}
                prev_base = np.concatenate([[0.0], res["baseline"][:-1]])
                np.testing.assert_allclose(res["modulator"], res["reward"] - prev_base, atol=1e-6)

            # First-step action and probability must match identically between F(g) and L(g).
            self.assertEqual(int(res_f["action"][0]), int(res_l16["action"][0]))
            self.assertAlmostEqual(float(res_f["p_eat"][0]), float(res_l16["p_eat"][0]), places=6)

            # 2x and 4x initial/updated weights must NOT be clipped down to ±4.
            if gain in (2.0, 4.0):
                self.assertGreater(float(np.max(np.abs(res_l16["weights"]))), 4.0)
                self.assertGreater(float(np.max(np.abs(res_f["weights"]))), 4.0)

    def test_clip16_positive_and_negative_boundaries_hand_checked(self):
        # Negative -16 boundary: start strictly inside (-16, +16) at g=5.32 (w2=-15.96),
        # walk 8 steps UP to top wall (0, 8), then push UP at t=8 so w2 crosses -16 (-16.0282 -> -16.0).
        neg_food = np.zeros((16, 16), dtype=np.float32)
        neg_noise = np.zeros((10, 5), dtype=np.float32)
        neg_noise[:, 0] = 50.0
        neg_clip = {
            k: np.asarray(v)
            for k, v in f.rollout_gain(neg_food, neg_noise, gain=5.32, learn=True, weight_clip=16.0).items()
        }
        neg_unclip = {
            k: np.asarray(v)
            for k, v in f.rollout_gain(neg_food, neg_noise, gain=5.32, learn=True, weight_clip=None).items()
        }
        neg_ref_clip = _hand_step_forager(neg_food, neg_noise, gain=5.32, learn=True, weight_clip=16.0)
        neg_ref_unclip = _hand_step_forager(neg_food, neg_noise, gain=5.32, learn=True, weight_clip=None)

        np.testing.assert_array_equal(neg_clip["clipped"][:8], 0)
        self.assertEqual(int(neg_clip["clipped"][8]), 1)
        self.assertEqual(int(neg_unclip["clipped"].sum()), 0)
        self.assertLess(float(neg_clip["raw_weights"][8, 2]), -16.0)
        self.assertAlmostEqual(float(neg_clip["weights"][8, 2]), -16.0, places=6)
        self.assertLess(float(neg_unclip["weights"][8, 2]), -16.0)
        np.testing.assert_allclose(neg_clip["weights"], neg_ref_clip["weights"], atol=5e-5)
        np.testing.assert_allclose(neg_clip["raw_weights"], neg_ref_clip["raw_weights"], atol=5e-5)
        np.testing.assert_allclose(neg_unclip["weights"], neg_ref_unclip["weights"], atol=5e-5)
        self.assertLessEqual(
            check_numpy_gain(neg_food, neg_noise, neg_clip, gain=5.32, learn=True, weight_clip=16.0), 5e-5
        )
        self.assertLessEqual(
            check_numpy_gain(neg_food, neg_noise, neg_unclip, gain=5.32, learn=True, weight_clip=None), 5e-5
        )

        # Positive +16 boundary: start with w1=15.75 < 16 at g=6.3, oscillate RIGHT/LEFT across two
        # food cells without eating; w1 crosses +16 on step t=2 (~16.142 -> +16.0).
        pos_food = np.zeros((16, 16), dtype=np.float32)
        pos_food[8, 8] = 3.0
        pos_food[8, 9] = 3.0
        pos_noise = np.zeros((4, 5), dtype=np.float32)
        for t in range(4):
            pos_noise[t, 1 if t % 2 == 0 else 3] = 50.0
        pos_clip = {
            k: np.asarray(v)
            for k, v in f.rollout_gain(pos_food, pos_noise, gain=6.3, learn=True, weight_clip=16.0).items()
        }
        pos_unclip = {
            k: np.asarray(v)
            for k, v in f.rollout_gain(pos_food, pos_noise, gain=6.3, learn=True, weight_clip=None).items()
        }
        pos_ref_clip = _hand_step_forager(pos_food, pos_noise, gain=6.3, learn=True, weight_clip=16.0)
        pos_ref_unclip = _hand_step_forager(pos_food, pos_noise, gain=6.3, learn=True, weight_clip=None)

        self.assertEqual(int(pos_clip["clipped"][1]), 0)
        self.assertEqual(int(pos_clip["clipped"][2]), 1)
        self.assertEqual(int(pos_unclip["clipped"].sum()), 0)
        self.assertLess(float(pos_clip["raw_weights"][1, 1]), 16.0)
        self.assertGreater(float(pos_clip["raw_weights"][2, 1]), 16.0)
        self.assertAlmostEqual(float(pos_clip["weights"][2, 1]), 16.0, places=6)
        self.assertGreater(float(pos_unclip["weights"][2, 1]), 16.0)
        np.testing.assert_allclose(pos_clip["weights"], pos_ref_clip["weights"], atol=5e-5)
        np.testing.assert_allclose(pos_clip["raw_weights"], pos_ref_clip["raw_weights"], atol=5e-5)
        np.testing.assert_allclose(pos_unclip["weights"], pos_ref_unclip["weights"], atol=5e-5)
        self.assertLessEqual(
            check_numpy_gain(pos_food, pos_noise, pos_clip, gain=6.3, learn=True, weight_clip=16.0), 5e-5
        )
        self.assertLessEqual(
            check_numpy_gain(pos_food, pos_noise, pos_unclip, gain=6.3, learn=True, weight_clip=None), 5e-5
        )

    def test_fixed_observation_probes_match_protocol_table_and_general_weights(self):
        # Expected percentages from docs/experiments/phase1-gain.md.
        table = {
            0.25: (0.26673, 0.31837, 0.29546, 0.24300),
            1.0: (0.52840, 0.75282, 0.61953, 0.40461),
            2.0: (0.83393, 0.97376, 0.86539, 0.64879),
            4.0: (0.99018, 0.99982, 0.98188, 0.93174),
        }
        for g, (exp_r, exp_h, exp_hr, exp_h4) in table.items():
            w = init_weights_for_gain(g)
            pr = probe_fixed_observations(w)
            x = math.exp(1.5 * g)
            y = math.exp(2.5 * g)
            self.assertAlmostEqual(float(pr["right_only_right"]), x / (x + 4.0), places=12)
            self.assertAlmostEqual(float(pr["here_only_eat"]), y / (y + 4.0), places=12)
            self.assertAlmostEqual(float(pr["here_and_right_eat"]), y / (y + x + 3.0), places=12)
            self.assertAlmostEqual(float(pr["here_and_all4_eat"]), y / (y + 4.0 * x), places=12)
            self.assertAlmostEqual(float(pr["right_only_right"]), exp_r, places=5)
            self.assertAlmostEqual(float(pr["here_only_eat"]), exp_h, places=5)
            self.assertAlmostEqual(float(pr["here_and_right_eat"]), exp_hr, places=5)
            self.assertAlmostEqual(float(pr["here_and_all4_eat"]), exp_h4, places=5)
            self.assertAlmostEqual(float(pr["empty_move"]), 0.2, places=12)
            self.assertAlmostEqual(float(pr["empty_eat"]), 0.2, places=12)

            # Verify first-step rollout p_eat matches probe directly on here-only / here+right / here+all4.
            for coords, key in (
                ([(8, 8)], "here_only_eat"),
                ([(8, 8), (8, 9)], "here_and_right_eat"),
                ([(8, 8), (7, 8), (8, 9), (9, 8), (8, 7)], "here_and_all4_eat"),
            ):
                food = np.zeros((16, 16), dtype=np.float32)
                for r, c in coords:
                    food[r, c] = 3.0
                noise = np.zeros((1, 5), dtype=np.float32)
                rf = f.rollout_gain(food, noise, gain=g, learn=False)
                rl = f.rollout_gain(food, noise, gain=g, learn=True)
                self.assertAlmostEqual(float(rf["p_eat"][0]), float(pr[key]), places=5)
                self.assertEqual(float(rf["p_eat"][0]), float(rl["p_eat"][0]))

        # Nonzero w3, w4, w5 must match forager.features(B=6, S=2) exactly.
        w_gen = np.array([2.2, 3.1, -4.5, -0.7, 1.3, -0.8], dtype=np.float32)
        pr_gen = probe_fixed_observations(w_gen)
        wall3 = jnp.zeros((3, 3), dtype=jnp.bool_)
        self.assertAlmostEqual(
            float(pr_gen["move_food_logit"]),
            float(w_gen[0] + 0.4 * w_gen[4] + 0.2 * w_gen[5]),
            places=6,
        )
        scenarios = [
            ("right_only_right", [(1, 2)], 1),
            ("here_only_eat", [(1, 1)], 4),
            ("here_and_right_eat", [(1, 1), (1, 2)], 4),
            ("here_and_all4_eat", [(1, 1), (0, 1), (1, 2), (2, 1), (1, 0)], 4),
        ]
        for key, cells, act_idx in scenarios:
            food3 = np.zeros((3, 3), dtype=np.float32)
            for r, c in cells:
                food3[r, c] = 3.0
            feat = np.asarray(f.features(jnp.asarray(food3), wall3, 6.0, 2.0), dtype=np.float64)
            logits = feat @ w_gen.astype(np.float64)
            p_jax_feat = np.exp(logits - logits.max())
            p_jax_feat /= p_jax_feat.sum()
            self.assertAlmostEqual(float(pr_gen[key]), float(p_jax_feat[act_idx]), places=6)


class TestGainIsolationAndReference(unittest.TestCase):
    def test_causal_isolation_and_no_leakage(self):
        food_a = np.zeros((16, 16), dtype=np.float32)
        food_a[8, 9] = 3.0
        food_b = food_a.copy()
        food_b[0, 0] = 3.0
        food_b[8, 11] = 3.0
        food_b[15, 15] = 3.0
        noise = np.zeros((4, 5), dtype=np.float32)
        noise_future = noise.copy()
        noise_future[2:] = np.array([[6.0, -5.0, 2.0, 0.0, 1.0], [-2.0, 3.0, 4.0, 1.0, -1.0]], dtype=np.float32)

        for _name, _label, gain, learn in CONDITION_SPECS:
            # Out-of-view food change does not affect first 2 steps.
            ra = f.rollout_gain(food_a, noise[:2], gain=gain, learn=learn)
            rb = f.rollout_gain(food_b, noise[:2], gain=gain, learn=learn)
            for key in ("action", "p_eat", "modulator", "weights", "raw_weights"):
                np.testing.assert_array_equal(np.asarray(ra[key]), np.asarray(rb[key]))

            # Future noise change does not leak into earlier steps.
            r1 = f.rollout_gain(food_a, noise, gain=gain, learn=learn)
            r2 = f.rollout_gain(food_a, noise_future, gain=gain, learn=learn)
            for key in ("action", "p_eat", "weights", "raw_weights"):
                np.testing.assert_array_equal(np.asarray(r1[key])[:2], np.asarray(r2[key])[:2])

            # Logging flag does not alter rollout outputs.
            r_nolog = f.rollout_gain(food_a, noise, gain=gain, learn=learn, log_raw_weights=False)
            self.assertNotIn("raw_weights", r_nolog)
            for key in LEGACY_KEYS:
                np.testing.assert_array_equal(np.asarray(r1[key]), np.asarray(r_nolog[key]))

        # Batched execution with another world does not contaminate map 0.
        other_food, other_noise = _make_world(888, 4)
        batch_res = exp11_gain.run_gain_batched(
            np.stack([food_a, other_food]),
            np.stack([noise, other_noise]),
            gain=2.0,
            learn=True,
        )
        # Hold XLA batch shape fixed while changing only the second row.
        # A scalar vs vmap comparison also changes the reduction layout of
        # the legacy B=3 diagnostic probe (one float32 ULP on the test GPU).
        duplicate = exp11_gain.run_gain_batched(
            np.stack([food_a, food_a]), np.stack([noise, noise]), gain=2.0, learn=True
        )
        single_res = f.rollout_gain(food_a, noise, gain=2.0, learn=True)
        one = exp11_gain.run_gain_batched(food_a[None], noise[None], gain=2.0, learn=True)
        self.assertEqual(batch_res.keys(), single_res.keys())
        for key in single_res:
            np.testing.assert_array_equal(batch_res[key][0], duplicate[key][0], err_msg=key)
            np.testing.assert_array_equal(one[key][0], single_res[key], err_msg=key)
        for key in ("action", "p_eat", "body", "reserve", "eaten", "weights", "raw_weights"):
            np.testing.assert_array_equal(batch_res[key][0], single_res[key], err_msg=key)

    def test_input_uniqueness_within_and_across_pilot_and_confirm(self):
        pilot_seeds = make_seeds("pilot", PILOT_N)
        confirm_seeds = make_seeds("confirm", 256)
        dry_seeds = make_seeds("dry", 2)
        self.assertEqual((int(pilot_seeds[0]), int(pilot_seeds[-1])), (19_000_000, 19_000_127))
        self.assertEqual((int(confirm_seeds[0]), int(confirm_seeds[-1])), (20_000_000, 20_000_255))
        self.assertEqual(dry_seeds.tolist(), [18_000_000, 18_000_001])

        pf, pn = exp11_gain.base.make_worlds(tuple(int(s) for s in pilot_seeds), 8)
        cf, cn = exp11_gain.base.make_worlds(tuple(int(s) for s in confirm_seeds), 8)
        chk = check_unique_inputs(
            confirm_seeds, cf, cn, other_seeds=pilot_seeds, other_foods=pf, other_noises=pn
        )
        self.assertTrue(chk["passed"])
        self.assertTrue(chk["cross_stage_seeds_checked"])
        self.assertTrue(chk["cross_stage_maps_checked"])
        self.assertEqual(chk["unique_maps"], 256)

        # Duplicate seeds / maps / noises within stage or across stages must fail.
        dup_s = pilot_seeds[:4].copy()
        dup_s[1] = dup_s[0]
        with self.assertRaises(ValueError):
            check_unique_inputs(dup_s, pf[:4], pn[:4])

        dup_f = pf[:4].copy()
        dup_f[2] = dup_f[0]
        with self.assertRaises(ValueError):
            check_unique_inputs(pilot_seeds[:4], dup_f, pn[:4])

        dup_n = pn[:4].copy()
        dup_n[3] = dup_n[1]
        with self.assertRaises(ValueError):
            check_unique_inputs(pilot_seeds[:4], pf[:4], dup_n)

        cross_f = cf[:4].copy()
        cross_f[0] = pf[0]
        with self.assertRaises(ValueError):
            check_unique_inputs(confirm_seeds[:4], cross_f, cn[:4], other_foods=pf[:4])

        cross_n = cn[:4].copy()
        cross_n[0] = pn[0]
        with self.assertRaises(ValueError):
            check_unique_inputs(confirm_seeds[:4], cf[:4], cross_n, other_noises=pn[:4])

        with self.assertRaises(ValueError):
            check_unique_inputs(confirm_seeds[:4], cf[:4], cn[:4], other_seeds=confirm_seeds[:4])

        bad_start = pf[:4].copy()
        bad_start[0, 8, 8] = 3.0
        with self.assertRaises(ValueError):
            check_unique_inputs(pilot_seeds[:4], bad_start, pn[:4])

    def test_numpy_reference_batch_single_death_and_negative_tampering(self):
        # Mix of empty-starvation map (dies on step 15, index 14) and rich/normal 96-step maps.
        f_empty = np.zeros((16, 16), dtype=np.float32)
        n_empty = np.random.default_rng(701).gumbel(size=(96, 5)).astype(np.float32)
        f1, n1 = _make_world(702, 96, 0.20)
        f2, n2 = _make_world(703, 96, 0.35)
        foods = np.stack([f_empty, f1, f2], axis=0)
        noises = np.stack([n_empty, n1, n2], axis=0)

        for name, _label, gain, learn in CONDITION_SPECS:
            res = exp11_gain.run_gain_batched(foods, noises, gain=gain, learn=learn, weight_clip=16.0)
            err_b = check_numpy_gain_batch(foods, noises, res, gain=gain, learn=learn, weight_clip=16.0)
            self.assertLessEqual(err_b, 5e-5, msg=name)
            for i in range(3):
                traj = {k: v[i] for k, v in res.items()}
                err_s = check_numpy_gain(foods[i], noises[i], traj, gain=gain, learn=learn, weight_clip=16.0)
                self.assertLessEqual(err_s, 5e-5, msg=f"{name}[{i}]")

            # Verify death step (index 14) and strict post-death freeze on empty map 0.
            self.assertTrue(bool(res["alive"][0, 13]))
            self.assertAlmostEqual(float(res["body"][0, 13]), 0.125, places=6)
            self.assertFalse(bool(res["alive"][0, 14]))
            self.assertGreaterEqual(int(res["action"][0, 14]), 0)
            self.assertAlmostEqual(float(res["spent"][0, 14]), 0.125, places=6)
            np.testing.assert_array_equal(res["action"][0, 15:], -1)
            np.testing.assert_array_equal(res["eaten"][0, 15:], 0.0)
            np.testing.assert_array_equal(res["spent"][0, 15:], 0.0)
            np.testing.assert_array_equal(res["weights"][0, 15:], np.broadcast_to(res["weights"][0, 14], (81, 6)))
            np.testing.assert_array_equal(res["raw_weights"][0, 15:], np.broadcast_to(res["weights"][0, 14], (81, 6)))
            np.testing.assert_array_equal(res["baseline"][0, 15:], res["baseline"][0, 14])

        # Negative tampering tests on L_2 batch.
        res_l2 = exp11_gain.run_gain_batched(foods, noises, gain=2.0, learn=True, weight_clip=16.0)

        # 1) Shifted noise
        bad_noise = np.roll(noises, 1, axis=1)
        with self.assertRaises(AssertionError):
            check_numpy_gain_batch(foods, bad_noise, res_l2, gain=2.0, learn=True, weight_clip=16.0)

        # 2) Perturbed weight / raw_weight / baseline update
        for field, delta in (("weights", 1e-3), ("raw_weights", 1e-3), ("baseline", 1e-3)):
            tampered = {k: v.copy() for k, v in res_l2.items()}
            tampered[field][1, 3] = tampered[field][1, 3] + np.float32(delta)
            with self.assertRaises(AssertionError, msg=field):
                check_numpy_gain_batch(foods, noises, tampered, gain=2.0, learn=True, weight_clip=16.0)

        # 3) Swapped paired rows (row 1 <-> row 2)
        swapped = {k: v.copy() for k, v in res_l2.items()}
        for k in swapped:
            swapped[k][[1, 2]] = swapped[k][[2, 1]]
        with self.assertRaises(AssertionError):
            check_numpy_gain_batch(foods, noises, swapped, gain=2.0, learn=True, weight_clip=16.0)

        # 4) Shifted death time (earlier and later) & post-death nonzero action
        early_death = {k: v.copy() for k, v in res_l2.items()}
        early_death["alive"][0, 13] = False
        with self.assertRaises(AssertionError):
            check_numpy_gain_batch(foods, noises, early_death, gain=2.0, learn=True, weight_clip=16.0)

        late_death = {k: v.copy() for k, v in res_l2.items()}
        late_death["alive"][0, 14] = True
        with self.assertRaises(AssertionError):
            check_numpy_gain_batch(foods, noises, late_death, gain=2.0, learn=True, weight_clip=16.0)

        dead_act = {k: v.copy() for k, v in res_l2.items()}
        dead_act["action"][0, 15] = 0
        with self.assertRaises(AssertionError):
            check_numpy_gain_batch(foods, noises, dead_act, gain=2.0, learn=True, weight_clip=16.0)

        # 5) Non-finite value & energy imbalance
        bad_nan = {k: v.copy() for k, v in res_l2.items()}
        bad_nan["raw_weights"][1, 0, 0] = np.float32(np.nan)
        with self.assertRaises(AssertionError):
            check_numpy_gain_batch(foods, noises, bad_nan, gain=2.0, learn=True, weight_clip=16.0)

        bad_energy = {k: v.copy() for k, v in res_l2.items()}
        bad_energy["food_total"][1, 0] = bad_energy["food_total"][1, 0] + np.float32(3.0)
        with self.assertRaises(AssertionError):
            check_numpy_gain_batch(foods, noises, bad_energy, gain=2.0, learn=True, weight_clip=16.0)

        # 6) Duplicate eating on already depleted cell
        dup_food = np.zeros((16, 16), dtype=np.float32)
        dup_food[8, 8] = 3.0
        dup_noise = np.zeros((3, 5), dtype=np.float32)
        dup_noise[:, 4] = 50.0  # EAT at (8,8) twice in a row
        dup_res = {k: np.asarray(v).copy() for k, v in f.rollout_gain(dup_food, dup_noise, gain=1.0, learn=True).items()}
        self.assertEqual(float(dup_res["eaten"][0]), 3.0)
        self.assertEqual(float(dup_res["eaten"][1]), 0.0)
        dup_res["eaten"][1] = np.float32(3.0)
        with self.assertRaises(AssertionError):
            check_numpy_gain(dup_food, dup_noise, dup_res, gain=1.0, learn=True)


class TestGainStatsSizingAndPipeline(unittest.TestCase):
    def test_simultaneous_bootstrap_and_edge_cases(self):
        diffs = {
            "0.25": np.array([3.0, 0.0, -3.0, 6.0, 9.0, 0.0], dtype=np.float64),
            "1": np.array([6.0, 3.0, 6.0, 9.0, 6.0, 3.0], dtype=np.float64),
            "2": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),  # all tied
            "4": np.array([-3.0, -6.0, -3.0, -9.0, -6.0, -3.0], dtype=np.float64),  # all negative
        }
        res = compare(diffs)
        one_constant = compare({**diffs, "4": np.full(6, -6.0)})
        self.assertEqual(one_constant["delta_4_minus_1"]["verdict"], "inconclusive")
        self.assertEqual(json.loads(json.dumps(res)), res)
        by_g = res["by_gain"]

        # Exact simultaneous bootstrap check using shared row indices and seed 110917.
        rng = np.random.default_rng(BOOT_SEED)
        expected_boot = {k: np.empty(BOOT_RESAMPLES, dtype=np.float64) for k in GAIN_LABELS}
        for start in range(0, BOOT_RESAMPLES, BOOT_CHUNK):
            idx = rng.integers(0, 6, size=(BOOT_CHUNK, 6))
            for k in GAIN_LABELS:
                expected_boot[k][start : start + BOOT_CHUNK] = diffs[k][idx].mean(axis=1)
        for k in GAIN_LABELS:
            exp_ci = np.percentile(expected_boot[k], [0.625, 99.375], method="linear").tolist()
            self.assertEqual(by_g[k]["ci"], exp_ci)

        # All-tied case: degenerate note and no population claim.
        self.assertTrue(by_g["2"]["degenerate"])
        self.assertIsNotNone(by_g["2"]["note"])
        self.assertEqual(by_g["2"]["ci"], [0.0, 0.0])
        self.assertEqual(by_g["2"]["sign_verdict"], "inconclusive")
        self.assertEqual(by_g["2"]["practical_bound_verdict"], "inconclusive")

        # Negative-only case.
        self.assertEqual((by_g["4"]["positive"], by_g["4"]["tied"], by_g["4"]["negative"]), (0, 0, 6))
        self.assertEqual(by_g["4"]["sample_direction"], "negative")
        self.assertEqual(by_g["4"]["sign_verdict"], "negative")
        self.assertEqual(by_g["4"]["practical_bound_verdict"], "refuted")

        # Delta(4) - Delta(1) conservative interval [L_4 - U_1, U_4 - L_1].
        l1, u1 = by_g["1"]["ci"]
        l4, u4 = by_g["4"]["ci"]
        c = res["delta_4_minus_1"]
        self.assertAlmostEqual(c["conservative_interval"][0], l4 - u1, places=12)
        self.assertAlmostEqual(c["conservative_interval"][1], u4 - l1, places=12)
        self.assertEqual(c["verdict"], "smaller_at_4")

        # Extreme outlier retained without dropping any rows.
        ext = {
            "0.25": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 300.0], dtype=np.float64),
            "1": np.array([0.0, 0.0, 0.0, 0.0, 0.0, -300.0], dtype=np.float64),
            "2": np.array([0.5, -0.5, 0.5, -0.5, 0.5, -0.5], dtype=np.float64),
            "4": np.array([1.0, 0.0, -1.0, 0.5, -0.5, 0.0], dtype=np.float64),
        }
        ext_res = compare(ext)
        self.assertEqual(ext_res["by_gain"]["0.25"]["n"], 6)
        self.assertAlmostEqual(ext_res["by_gain"]["0.25"]["mean"], 50.0)
        self.assertAlmostEqual(ext_res["by_gain"]["1"]["mean"], -50.0)
        self.assertFalse(ext_res["by_gain"]["1"]["direction_prediction_met"])
        self.assertEqual(ext_res["by_gain"]["2"]["practical_bound_verdict"], "within_bound")

        # Invalid inputs: missing gain key (cannot drop a comparison), extra key, N<2, NaN/Inf, mismatched length.
        with self.assertRaises(ValueError):
            compare({k: diffs[k] for k in ("0.25", "1", "2")})
        with self.assertRaises(ValueError):
            compare({**diffs, "8": diffs["4"]})
        with self.assertRaises(ValueError):
            compare({k: v[:1] for k, v in diffs.items()})
        with self.assertRaises(ValueError):
            compare({**diffs, "4": diffs["4"][:5]})
        bad_nan = diffs["1"].copy()
        bad_nan[2] = np.nan
        with self.assertRaises(ValueError):
            compare({**diffs, "1": bad_nan})
        bad_inf = diffs["2"].copy()
        bad_inf[0] = np.inf
        with self.assertRaises(ValueError):
            compare({**diffs, "2": bad_inf})

    def test_choose_confirm_n_bounds_and_protocol_table(self):
        # Protocol table checks (docs/experiments/phase1-gain.md).
        expected = [
            (9.70146, 640, 0.959, True),
            (13.0, 1088, 0.985, True),
            (16.0, 1600, 1.000, True),
            (18.0, 2048, 0.994, True),
        ]
        for s_val, exp_n, exp_hw, exp_ok in expected:
            r = choose_confirm_n({"0.25": 1.0, "1": s_val, "2": 2.0, "4": 3.0})
            self.assertEqual(r["confirm_n"], exp_n)
            self.assertAlmostEqual(r["predicted_halfwidth"], exp_hw, places=3)
            self.assertEqual(r["adequate"], exp_ok)
            self.assertEqual(r["precision_shortfall"], not exp_ok)

        # Lower and upper clamp checks.
        r0 = choose_confirm_n([0.0, 0.0, 0.0, 0.0])
        self.assertEqual((r0["raw_n"], r0["confirm_n"], r0["adequate"]), (0, 256, True))

        r_low = choose_confirm_n([4.0, 5.0, 3.0, 2.0])
        self.assertEqual((r_low["raw_n"], r_low["confirm_n"], r_low["adequate"]), (192, 256, True))

        r_cap = choose_confirm_n([10.0, 18.2, 12.0, 9.0])
        self.assertEqual(r_cap["confirm_n"], 2048)
        self.assertFalse(r_cap["adequate"])
        self.assertTrue(r_cap["precision_shortfall"])
        self.assertGreater(r_cap["predicted_halfwidth"], 1.0)

        for bad in (
            [-1.0, 1.0, 1.0, 1.0],
            [float("nan"), 1.0, 1.0, 1.0],
            [1.0, float("inf"), 1.0, 1.0],
            [1.0, 2.0, 3.0],
            {"0.25": 1.0, "1": 2.0, "2": 3.0},
        ):
            with self.assertRaises(ValueError):
                choose_confirm_n(bad)  # type: ignore[arg-type]

    def test_summary_miss_rate_last_valid_prediction_and_plots(self):
        # World 0 has 0 empty steps (all occupied -> miss_rate is NaN); World 1 dies on step 2.
        w0 = np.array([1.5, 2.5, -3.0, 0.0, 0.0, 0.0], dtype=np.float32)
        w1 = np.array([2.0, 2.5, -3.0, 0.5, 0.2, -0.1], dtype=np.float32)
        w2 = np.array([1.0, 2.5, -3.0, -0.4, 0.0, 0.0], dtype=np.float32)
        fake = {
            "action": np.array([[4, 4, 4], [1, 4, -1]], dtype=np.int32),
            "alive": np.array([[True, True, True], [True, False, False]], dtype=bool),
            "seen_here": np.array([[True, True, True], [False, False, False]], dtype=bool),
            "eaten": np.array([[3.0, 3.0, 3.0], [0.0, 0.0, 0.0]], dtype=np.float32),
            "clipped": np.array([[0, 0, 0], [0, 1, 0]], dtype=np.int32),
            "weights": np.array([[w0, w1, w1], [w0, w2, w2]], dtype=np.float32),
            "raw_weights": np.array([[w0, w1, w1], [w0, w2 + np.array([0, 0, -0.5, 0, 0, 0], dtype=np.float32), w2]], dtype=np.float32),
        }
        np.testing.assert_array_equal(last_valid_indices(fake["action"]), [2, 1])
        pm, summ = summarize_condition(fake, gain=1.0, learn=True)
        self.assertTrue(math.isnan(float(pm["miss_rate"][0])))
        self.assertAlmostEqual(float(pm["miss_rate"][1]), 0.5)
        self.assertEqual(summ["miss_rate_worlds"], 1)
        self.assertAlmostEqual(summ["miss_rate_mean"], 0.5)
        self.assertEqual(summ["died"], 1)
        self.assertEqual(summ["never_ate"], 1)
        self.assertEqual(summ["clipped_neg_total"], 1)
        self.assertEqual(summ["clipped_pos_total"], 0)
        # Last valid step includes world 1 (died at step 2) as well as world 0 (survived).
        self.assertAlmostEqual(float(pm["end_w3"][0]), 0.5, places=6)
        self.assertAlmostEqual(float(pm["end_w3"][1]), -0.4, places=6)

        # End-to-end confirm design reading pilot summary, writing prediction.md, and plotting.
        foods, noises = exp11_gain.base.make_worlds((18_000_000, 18_000_001, 18_000_002, 18_000_003), 16)
        per_map_all = {}
        cond_summaries = {}
        for name, _label, gain, learn in CONDITION_SPECS:
            res = exp11_gain.run_gain_batched(foods, noises, gain=gain, learn=learn)
            pm_c, s_c = summarize_condition(res, gain=gain, learn=learn)
            per_map_all[name] = pm_c
            cond_summaries[name] = s_c
        diffs = {
            g: per_map_all[f"L_{g}"]["intake"] - per_map_all[f"F_{g}"]["intake"] for g in GAIN_LABELS
        }
        comp = compare(diffs)
        comp["cumulative_checkpoints"] = summarize_cumulative_diffs(per_map_all, 16)
        self.assertIn("14", comp["cumulative_checkpoints"]["1"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pilot_summary = {
                "exp_id": "exp11_pilot_test",
                "git_commit": "0123456789abcdef",
                "stage": "pilot",
                "status": "ok",
                "n_maps": PILOT_N,
                "comparisons": {
                    "by_gain": {
                        "0.25": {"sd": 8.0},
                        "1": {"sd": 13.0},
                        "2": {"sd": 6.0},
                        "4": {"sd": 5.0},
                    }
                },
                "sample_size": choose_confirm_n({"0.25": 8.0, "1": 13.0, "2": 6.0, "4": 5.0}),
            }
            p_path = tmp_dir / "pilot_summary.json"
            p_path.write_text(json.dumps(pilot_summary), encoding="utf-8")

            n_maps, sizing, pilot_meta = exp11_gain.design("confirm", p_path)
            self.assertEqual(n_maps, 1088)
            assert sizing is not None and pilot_meta is not None

            exp11_gain.write_prediction(
                tmp_dir,
                stage="confirm",
                exp_id="exp11_confirm_test",
                commit="abcdef0",
                n_maps=n_maps,
                seed_base=20_000_000,
                sizing=sizing,
                pilot_meta=pilot_meta,
            )
            pred_text = (tmp_dir / "prediction.md").read_text(encoding="utf-8")
            self.assertIn("実験11　事前計画", pred_text)
            self.assertIn("exp11_pilot_test", pred_text)
            self.assertIn("確定 N = 1088", pred_text)

            p1 = tmp_dir / "intake.png"
            p2 = tmp_dir / "mechanics.png"
            plot_gain_comparison(comp, "pilot", 4, p1)
            plot_gain_mechanics(cond_summaries, "pilot", 4, p2)
            self.assertGreater(p1.stat().st_size, 0)
            self.assertGreater(p2.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
