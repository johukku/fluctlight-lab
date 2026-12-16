"""Unit and regression tests for experiment 10 (shared vs split approach weights)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)

from fluctlight.models import forager as f
from fluctlight.models import sharing as s_mod
from fluctlight.sharing import (
    BOOT_RESAMPLES,
    BOOT_SEED,
    both_contexts,
    check_unique_inputs,
    choose_confirm_n,
    compare,
    make_seed_pairs,
    summarize_rollout,
    summarize_vector,
)
from fluctlight.sharing_plot import plot_secondary, plot_sharing
from fluctlight.sharing_reference import check_numpy_sharing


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


class TestSharingModel(unittest.TestCase):
    def test_s_reproduces_original_c_and_initial_agreement(self):
        cases = [
            _make_world(101, 96, 0.20),
            _make_world(102, 96, 0.20),
            _make_world(103, 96, 0.45),
            (np.zeros((16, 16), dtype=np.float32), _make_world(104, 25, 0.0)[1]),
        ]
        init_keys = (
            "action", "p_eat", "eaten", "spent", "body", "reserve",
            "y", "x", "alive", "reward", "baseline", "modulator",
        )
        for food, noise in cases:
            res_c = {k: np.asarray(v) for k, v in f.rollout(food, noise, "learn").items()}
            res_s = {k: np.asarray(v) for k, v in s_mod.rollout(food, noise, "S").items()}
            res_h = {k: np.asarray(v) for k, v in s_mod.rollout(food, noise, "H").items()}
            res_d = {k: np.asarray(v) for k, v in s_mod.rollout(food, noise, "D").items()}

            self.assertEqual(set(res_s.keys()), set(res_c.keys()))
            for key in res_c:
                if key == "weights":
                    np.testing.assert_array_equal(res_s["weights"][:, :6], res_c["weights"])
                    np.testing.assert_array_equal(res_s["weights"][:, 6], res_s["weights"][:, 0])
                else:
                    np.testing.assert_array_equal(res_s[key], res_c[key], err_msg=f"S!=C on {key}")

            np.testing.assert_array_equal(res_h["weights"][:, 6], res_h["weights"][:, 0])
            for key in init_keys:
                np.testing.assert_array_equal(res_h[key][0], res_s[key][0], err_msg=f"H!=S t=0 {key}")
                np.testing.assert_array_equal(res_d[key][0], res_s[key][0], err_msg=f"D!=S t=0 {key}")

        # Eval clone regression for S against original frozen-weight forager rollout.
        train_food, train_noise = cases[0]
        eval_food, eval_noise = _make_world(201, 96, 0.20)
        w14_s = np.asarray(s_mod.rollout(train_food, train_noise, "S")["weights"][13], dtype=np.float32)
        ev_s = {k: np.asarray(v) for k, v in s_mod.rollout(eval_food, eval_noise, "eval", eval_weights=w14_s).items()}
        ev_orig = {
            k: np.asarray(v)
            for k, v in f.rollout(eval_food, eval_noise, "reflex", eval_weights=w14_s[:6]).items()
        }
        for key in ev_orig:
            if key == "weights":
                np.testing.assert_array_equal(ev_s["weights"][:, :6], ev_orig["weights"])
                np.testing.assert_array_equal(ev_s["weights"][:, 6], ev_s["weights"][:, 0])
            elif key != "trace_max":
                np.testing.assert_array_equal(ev_s[key], ev_orig[key], err_msg=f"eval S!=orig on {key}")

    def test_d_and_h_hand_calculation_three_steps(self):
        food = np.zeros((16, 16), dtype=np.float32)
        food[8, 9] = 3.0
        food[8, 10] = 3.0
        noise = np.zeros((3, 5), dtype=np.float32)

        res_s = {k: np.asarray(v) for k, v in s_mod.rollout(food, noise, "S").items()}
        res_h = {k: np.asarray(v) for k, v in s_mod.rollout(food, noise, "H").items()}
        res_d = {k: np.asarray(v) for k, v in s_mod.rollout(food, noise, "D").items()}

        np.testing.assert_array_equal(res_d["action"], [1, 4, 1])

        # Hand calculation of D across all 3 steps (empty -> occupied -> empty).
        f32 = np.float32
        w = np.array([1.5, 2.5, -3.0, 0.0, 0.0, 0.0, 1.5], dtype=f32)
        e = np.zeros(7, dtype=f32)
        b_base = f32(0.0)
        body = f32(6.0)
        reserve = f32(2.0)

        # Step descriptors: (here_food, right_food, expected_action, eats_now)
        step_specs = [
            (f32(0.0), f32(3.0), 1, False),
            (f32(3.0), f32(3.0), 4, True),
            (f32(0.0), f32(3.0), 1, False),
        ]
        expected_w = []
        for t, (here_f, right_f, exp_act, eats) in enumerate(step_specs):
            h = max(f32(0.0), f32(1.0) - body / f32(10.0))
            s = min(f32(1.0), reserve / f32(10.0))
            m = right_f / f32(3.0)
            c = here_f / f32(3.0)
            X = np.zeros((5, 6), dtype=f32)
            X[1] = [m, 0.0, 0.0, 0.0, h * m, s * m]
            X[4] = [0.0, c, 0.0, 1.0, h * c, s * c]

            occupied = here_f > f32(0.0)
            w_eff = w[:6].copy()
            if occupied:
                w_eff[0] = w[6]
            logits = X @ w_eff
            probs = _softmax_f32(logits)
            act = int(np.argmax(logits))
            self.assertEqual(act, exp_act)

            new_body = body + (here_f if eats else f32(0.0)) - f32(0.5625)
            d_old = (f32(1.0) - body / f32(10.0)) ** 2
            d_new = (f32(1.0) - new_body / f32(10.0)) ** 2
            reward = f32(d_old - d_new)
            mod = f32(reward - b_base)
            b_base = f32(b_base + f32(0.1) * mod)

            onehot = np.zeros(5, dtype=f32)
            onehot[act] = f32(1.0)
            score6 = (X.T @ (onehot - probs)).astype(f32)
            score7 = np.array(
                [
                    f32(0.0) if occupied else score6[0],
                    score6[1],
                    score6[2],
                    score6[3],
                    score6[4],
                    score6[5],
                    score6[0] if occupied else f32(0.0),
                ],
                dtype=f32,
            )
            e = (f32(0.8) * e + score7).astype(f32)
            w = np.clip(w + (f32(1.5) * mod) * e, f32(-4.0), f32(4.0)).astype(f32)
            expected_w.append(w.copy())
            body = new_body

            self.assertAlmostEqual(float(res_d["reward"][t]), float(reward), places=5)
            self.assertAlmostEqual(float(res_d["modulator"][t]), float(mod), places=5)
            self.assertAlmostEqual(float(res_d["baseline"][t]), float(b_base), places=5)
            np.testing.assert_allclose(res_d["weights"][t], w, atol=1e-5)

        # Step 0: context A only -> wB unchanged, and THEORY.md §15 u-increment matches H and 0.5*S.
        self.assertEqual(float(res_d["weights"][0, 6]), 1.5)
        self.assertNotEqual(float(res_d["weights"][0, 0]), 1.5)
        u_d0 = 0.5 * (float(res_d["weights"][0, 0]) + float(res_d["weights"][0, 6]))
        self.assertAlmostEqual(u_d0, float(res_h["weights"][0, 0]), places=6)
        self.assertAlmostEqual(
            float(res_h["weights"][0, 0]) - 1.5,
            0.5 * (float(res_s["weights"][0, 0]) - 1.5),
            places=6,
        )
        np.testing.assert_allclose(res_h["weights"][0, 1:6], res_s["weights"][0, 1:6], atol=1e-6)

        # Step 1: eating on occupied cell with neighbor food raises wA (via decayed eA) and lowers wB.
        self.assertGreater(float(res_d["weights"][1, 0]), float(res_d["weights"][0, 0]))
        self.assertLess(float(res_d["weights"][1, 6]), float(res_d["weights"][0, 6]))
        self.assertGreater(float(res_d["weights"][1, 0]), float(res_d["weights"][1, 6]))

        # Step 2: context A again, yet wB still updates because decayed eB != 0.
        self.assertFalse(bool(res_d["seen_here"][2]))
        self.assertNotEqual(float(res_d["weights"][2, 6]), float(res_d["weights"][1, 6]))

    def test_clipping_per_real_coefficient(self):
        # Eat at (1, 8) to lift baseline, then push into top wall (0, 8) repeatedly until w[2] clips at -4.
        food = np.zeros((16, 16), dtype=np.float32)
        food[1, 8] = 3.0
        noise = np.zeros((22, 5), dtype=np.float32)
        # t=0..6: UP to (1,8); t=7: EAT; t=8..21: UP into top wall at (0,8).
        noise[:, 0] = 20.0
        noise[7, 0] = 0.0
        noise[7, 4] = 20.0

        for arm in ("S", "H", "D"):
            res = {k: np.asarray(v) for k, v in s_mod.rollout(food, noise, arm).items()}
            self.assertGreater(int(res["clipped"].sum()), 0, msg=f"{arm} did not clip")
            self.assertTrue(np.all(np.abs(res["weights"]) <= 4.0))
            self.assertAlmostEqual(float(np.min(res["weights"][:, 2])), -4.0, places=6)
            err = check_numpy_sharing(food, noise, res, arm)
            self.assertLessEqual(err, 5e-5)

    def test_left_right_reflection_symmetry(self):
        rng = np.random.default_rng(777)
        food = np.zeros((16, 16), dtype=np.float32)
        food[:, 1:] = ((rng.random((16, 15)) < 0.35) * 3).astype(np.float32)
        food[8, 8] = 0.0
        food_flip = np.zeros_like(food)
        food_flip[:, 1:] = food[:, 15:0:-1]

        # 6 steps from (8, 8) stays strictly inside x in [2, 14] and 3x3 views stay inside [1, 15].
        noise = rng.gumbel(size=(6, 5)).astype(np.float32)
        noise_flip = noise[:, [0, 3, 2, 1, 4]]
        swap_action = np.array([0, 3, 2, 1, 4], dtype=np.int32)

        eval_w = np.array([2.1, 2.5, -3.0, 0.2, 0.1, -0.1, 0.7], dtype=np.float32)
        for arm in ("S", "H", "D", "eval"):
            kw = {"eval_weights": eval_w} if arm == "eval" else {}
            r1 = {k: np.asarray(v) for k, v in s_mod.rollout(food, noise, arm, **kw).items()}
            r2 = {k: np.asarray(v) for k, v in s_mod.rollout(food_flip, noise_flip, arm, **kw).items()}

            np.testing.assert_array_equal(r2["y"], r1["y"])
            np.testing.assert_array_equal(r2["x"], 16 - r1["x"])
            np.testing.assert_array_equal(r2["action"], swap_action[r1["action"]])
            for exact_key in ("alive", "body", "reserve", "eaten", "spent", "clipped"):
                np.testing.assert_array_equal(r2[exact_key], r1[exact_key], err_msg=f"{arm}/{exact_key}")
            for close_key in ("reward", "baseline", "modulator", "p_eat", "weights"):
                np.testing.assert_allclose(r2[close_key], r1[close_key], atol=1e-5, err_msg=f"{arm}/{close_key}")

    def test_death_step_and_post_death_freeze(self):
        food = np.zeros((16, 16), dtype=np.float32)
        noise = np.random.default_rng(555).gumbel(size=(25, 5)).astype(np.float32)
        eval_w = np.array([1.2, 2.4, -2.8, 0.3, 0.1, -0.2, 0.9], dtype=np.float32)

        for arm in ("S", "H", "D", "eval"):
            kw = {"eval_weights": eval_w} if arm == "eval" else {}
            res = {k: np.asarray(v) for k, v in s_mod.rollout(food, noise, arm, **kw).items()}

            self.assertTrue(bool(res["alive"][13]))
            self.assertAlmostEqual(float(res["body"][13]), 0.125, places=6)
            self.assertFalse(bool(res["alive"][14]))
            self.assertEqual(float(res["body"][14]), 0.0)
            self.assertEqual(float(res["reserve"][14]), 0.0)
            self.assertAlmostEqual(float(res["spent"][14]), 0.125, places=6)
            self.assertGreaterEqual(int(res["action"][14]), 0)
            self.assertLessEqual(int(res["action"][14]), 4)

            if arm != "eval":
                # Weights still update on the step of death (matching forager.py).
                self.assertFalse(np.array_equal(res["weights"][14], res["weights"][13]))

            # Post-death steps (t >= 15) must be strictly frozen.
            np.testing.assert_array_equal(res["action"][15:], -1)
            np.testing.assert_array_equal(res["alive"][15:], False)
            np.testing.assert_array_equal(res["eaten"][15:], 0.0)
            np.testing.assert_array_equal(res["spent"][15:], 0.0)
            np.testing.assert_array_equal(res["reward"][15:], 0.0)
            np.testing.assert_array_equal(res["modulator"][15:], 0.0)
            np.testing.assert_array_equal(res["clipped"][15:], 0)
            np.testing.assert_array_equal(res["weights"][15:], np.tile(res["weights"][14], (10, 1)))
            np.testing.assert_array_equal(res["baseline"][15:], np.full(10, res["baseline"][14], dtype=np.float32))

            err = check_numpy_sharing(food, noise, res, arm, **kw)
            self.assertLessEqual(err, 5e-5)

    def test_data_leakage_and_eval_isolation(self):
        food_a = np.zeros((16, 16), dtype=np.float32)
        food_a[8, 9] = 3.0
        food_b = food_a.copy()
        food_b[0, 0] = 3.0
        food_b[8, 11] = 3.0
        food_b[15, 15] = 3.0
        noise = np.zeros((4, 5), dtype=np.float32)
        eval_w = np.array([2.0, 2.5, -3.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)

        for arm in ("S", "H", "D", "eval"):
            kw = {"eval_weights": eval_w} if arm == "eval" else {}
            r_a = s_mod.rollout(food_a, noise[:2], arm, **kw)
            r_b = s_mod.rollout(food_b, noise[:2], arm, **kw)
            for key in ("action", "p_eat", "modulator", "weights"):
                np.testing.assert_array_equal(np.asarray(r_a[key]), np.asarray(r_b[key]), err_msg=f"{arm}/{key}")

            # Future noise must not leak into earlier steps.
            noise_alt = noise.copy()
            noise_alt[2:] = np.array([[5.0, -5.0, 3.0, 0.0, 1.0], [-1.0, 2.0, 3.0, 4.0, 5.0]], dtype=np.float32)
            r_early = s_mod.rollout(food_a, noise, arm, **kw)
            r_alt = s_mod.rollout(food_a, noise_alt, arm, **kw)
            for key in ("action", "weights"):
                np.testing.assert_array_equal(np.asarray(r_early[key])[:2], np.asarray(r_alt[key])[:2])

        # Learning arms must reject eval_weights; eval arm must require valid shape [7].
        for arm in ("S", "H", "D"):
            with self.assertRaises(ValueError):
                s_mod.rollout(food_a, noise, arm, eval_weights=eval_w)
        with self.assertRaises(ValueError):
            s_mod.rollout(food_a, noise, "eval")
        with self.assertRaises(ValueError):
            s_mod.rollout(food_a, noise, "eval", eval_weights=eval_w[:6])

        # Eval clone with wA=+4, wB=-4 must use wA on empty cell and wB on occupied cell while staying frozen.
        split_w = np.array([4.0, 0.0, -3.0, 0.0, 0.0, 0.0, -4.0], dtype=np.float32)
        food_occ = np.zeros((16, 16), dtype=np.float32)
        food_occ[8, 9] = 3.0
        food_occ[8, 10] = 3.0
        ev = {k: np.asarray(v) for k, v in s_mod.rollout(food_occ, np.zeros((2, 5), dtype=np.float32), "eval", eval_weights=split_w).items()}
        self.assertEqual(int(ev["action"][0]), 1)  # empty (8,8) uses wA=+4 -> RIGHT to (8,9)
        self.assertNotEqual(int(ev["action"][1]), 1)  # occupied (8,9) uses wB=-4 -> does not go RIGHT
        np.testing.assert_array_equal(ev["weights"], np.tile(split_w, (2, 1)))
        self.assertEqual(int(ev["clipped"].sum()), 0)
        self.assertEqual(float(ev["delta_max"].max()), 0.0)

        # Duplicate / overlapping input detection.
        ts, es = make_seed_pairs("dry", 2)
        tf, tn = zip(*(_make_world(int(s), 4) for s in ts))
        ef, en = zip(*(_make_world(int(s), 4) for s in es))
        tf_a, tn_a = np.stack(tf), np.stack(tn)
        ef_a, en_a = np.stack(ef), np.stack(en)
        chk = check_unique_inputs(ts, es, tf_a, tn_a, ef_a, en_a)
        self.assertTrue(chk["passed"])
        self.assertEqual(chk["unique_maps"], 4)

        with self.assertRaises(ValueError):
            check_unique_inputs(np.array([1, 1]), es, tf_a, tn_a, ef_a, en_a)
        with self.assertRaises(ValueError):
            check_unique_inputs(ts, ts, tf_a, tn_a, ef_a, en_a)
        dup_ef = ef_a.copy()
        dup_ef[0] = tf_a[0]
        with self.assertRaises(ValueError):
            check_unique_inputs(ts, es, tf_a, tn_a, dup_ef, en_a)
        dup_en = en_a.copy()
        dup_en[0] = tn_a[0]
        with self.assertRaises(ValueError):
            check_unique_inputs(ts, es, tf_a, tn_a, ef_a, dup_en)
        bad_start = tf_a.copy()
        bad_start[0, 8, 8] = 3.0
        with self.assertRaises(ValueError):
            check_unique_inputs(ts, es, bad_start, tn_a, ef_a, en_a)

    def test_numpy_reference_full_96_steps_and_error_detection(self):
        for idx in range(3):
            t_food, t_noise = _make_world(300 + idx, 96)
            e_food, e_noise = _make_world(400 + idx, 96)
            for arm in ("S", "H", "D"):
                t_res = {k: np.asarray(v) for k, v in s_mod.rollout(t_food, t_noise, arm).items()}
                self.assertLessEqual(check_numpy_sharing(t_food, t_noise, t_res, arm), 5e-5)

                snap = np.array(t_res["weights"][13], dtype=np.float32, copy=True)
                e_res = {
                    k: np.asarray(v)
                    for k, v in s_mod.rollout(e_food, e_noise, "eval", eval_weights=snap).items()
                }
                self.assertLessEqual(
                    check_numpy_sharing(e_food, e_noise, e_res, "eval", eval_weights=snap),
                    5e-5,
                )

        # Negative tests: verify check_numpy_sharing rejects subtle and gross errors.
        food, noise = _make_world(310, 20)
        res = {k: np.asarray(v).copy() for k, v in s_mod.rollout(food, noise, "D").items()}

        bad_act = {k: v.copy() for k, v in res.items()}
        bad_act["action"][0] = (int(bad_act["action"][0]) + 1) % 5
        with self.assertRaises(AssertionError):
            check_numpy_sharing(food, noise, bad_act, "D")

        bad_w = {k: v.copy() for k, v in res.items()}
        bad_w["weights"][5, 0] += np.float32(1e-3)
        with self.assertRaises(AssertionError):
            check_numpy_sharing(food, noise, bad_w, "D")

        bad_p = {k: v.copy() for k, v in res.items()}
        bad_p["p_eat"][2] += np.float32(1e-3)
        with self.assertRaises(AssertionError):
            check_numpy_sharing(food, noise, bad_p, "D")

        bad_energy = {k: v.copy() for k, v in res.items()}
        bad_energy["food_total"][0] += np.float32(3.0)
        with self.assertRaises(AssertionError):
            check_numpy_sharing(food, noise, bad_energy, "D")

        bad_nan = {k: v.copy() for k, v in res.items()}
        bad_nan["reward"][0] = np.float32(np.nan)
        with self.assertRaises(AssertionError):
            check_numpy_sharing(food, noise, bad_nan, "D")

        # Eval weight mutation & non-finite eval_weights.
        snap = res["weights"][13].copy()
        ev = {k: np.asarray(v).copy() for k, v in s_mod.rollout(food, noise, "eval", eval_weights=snap).items()}
        ev["weights"][1, 6] += np.float32(1e-6)
        with self.assertRaises(AssertionError):
            check_numpy_sharing(food, noise, ev, "eval", eval_weights=snap)

        nan_w = snap.copy()
        nan_w[6] = np.float32(np.nan)
        ev_nan = s_mod.rollout(food, noise[:2], "eval", eval_weights=nan_w)
        self.assertFalse(bool(np.all(np.asarray(ev_nan["finite"]))))
        with self.assertRaises(ValueError):
            check_numpy_sharing(food, noise[:2], {k: np.asarray(v) for k, v in ev_nan.items()}, "eval", eval_weights=nan_w)

    def test_probe_probs_hand_calculation(self):
        w = np.array([2.0, 2.5, -3.0, 0.5, 0.4, -0.3, -1.0], dtype=np.float32)
        pr = {k: float(np.asarray(v)) for k, v in s_mod.probe_probs(w).items()}

        # B=6 -> h=0.4, S=2 -> s=0.2, right=3 -> m=1.
        h, s = 0.4, 0.2
        logits_empty = np.array([0.0, w[0] + h * w[4] + s * w[5], 0.0, 0.0, w[3]], dtype=np.float64)
        p_empty = np.exp(logits_empty - logits_empty.max())
        p_empty /= p_empty.sum()

        logits_occ = np.array(
            [0.0, w[6] + h * w[4] + s * w[5], 0.0, 0.0, w[1] + w[3] + h * w[4] + s * w[5]],
            dtype=np.float64,
        )
        p_occ = np.exp(logits_occ - logits_occ.max())
        p_occ /= p_occ.sum()

        self.assertAlmostEqual(pr["empty_approach"], float(p_empty[1]), places=6)
        self.assertAlmostEqual(pr["empty_eat"], float(p_empty[4]), places=6)
        self.assertAlmostEqual(pr["occupied_approach"], float(p_occ[1]), places=6)
        self.assertAlmostEqual(pr["occupied_eat"], float(p_occ[4]), places=6)

        # Changing only wB must not affect empty probe; changing only wA must not affect occupied probe.
        w_alt_b = w.copy()
        w_alt_b[6] = 3.5
        w_alt_a = w.copy()
        w_alt_a[0] = -2.5
        batched = {k: np.asarray(v) for k, v in s_mod.probe_probs(np.stack([w, w_alt_b, w_alt_a])).items()}
        self.assertEqual(batched["empty_approach"].shape, (3,))
        self.assertAlmostEqual(float(batched["empty_approach"][0]), float(batched["empty_approach"][1]), places=6)
        self.assertAlmostEqual(float(batched["empty_eat"][0]), float(batched["empty_eat"][1]), places=6)
        self.assertAlmostEqual(float(batched["occupied_approach"][0]), float(batched["occupied_approach"][2]), places=6)
        self.assertAlmostEqual(float(batched["occupied_eat"][0]), float(batched["occupied_eat"][2]), places=6)


class TestSharingStatsAndUtils(unittest.TestCase):
    def test_choose_confirm_n(self):
        r0 = choose_confirm_n(0.0, 0.0)
        self.assertEqual((r0["raw_n"], r0["confirm_n"], r0["adequate"]), (0, 256, True))

        r_low = choose_confirm_n(5.0, 4.0)
        self.assertEqual((r_low["raw_n"], r_low["confirm_n"], r_low["adequate"]), (128, 256, True))

        r_mid = choose_confirm_n(10.0, 8.0)
        self.assertEqual((r_mid["raw_n"], r_mid["confirm_n"], r_mid["adequate"]), (512, 512, True))

        r_second = choose_confirm_n(8.0, 12.0)
        self.assertEqual((r_second["raw_n"], r_second["confirm_n"], r_second["adequate"]), (768, 768, True))

        r_cap = choose_confirm_n(30.0, 10.0)
        self.assertEqual(r_cap["confirm_n"], 2048)
        self.assertFalse(r_cap["adequate"])

        for bad in ((-1.0, 1.0), (float("nan"), 1.0), (1.0, float("inf"))):
            with self.assertRaises(ValueError):
                choose_confirm_n(*bad)

    def test_compare_paired_bootstrap_exact(self):
        ds = np.array([3.0, 0.0, -3.0, 6.0, 0.0], dtype=np.float64)
        dh = np.array([3.0, 3.0, 3.0, 3.0, 3.0], dtype=np.float64)
        res = compare({"D-S": ds, "D-H": dh})
        self.assertEqual(json.loads(json.dumps(res)), res)

        self.assertEqual(res["D-S"]["n"], 5)
        self.assertAlmostEqual(res["D-S"]["mean"], 1.2)
        self.assertAlmostEqual(res["D-S"]["sd"], float(np.std(ds, ddof=1)))
        self.assertAlmostEqual(res["D-S"]["median"], 0.0)
        self.assertEqual((res["D-S"]["positive"], res["D-S"]["tied"], res["D-S"]["negative"]), (2, 2, 1))
        self.assertEqual(res["D-H"]["ci"], [3.0, 3.0])

        rng = np.random.default_rng(BOOT_SEED)
        boots = np.concatenate(
            [ds[rng.integers(0, 5, size=(200, 5))].mean(axis=1) for _ in range(BOOT_RESAMPLES // 200)]
        )
        expected_ci = np.percentile(boots, [1.25, 98.75], method="linear").tolist()
        self.assertEqual(res["D-S"]["ci"], expected_ci)

        with self.assertRaises(ValueError):
            compare({"D-S": ds})
        with self.assertRaises(ValueError):
            compare({"D-S": ds[:1], "D-H": dh[:1]})
        with self.assertRaises(ValueError):
            compare({"D-S": ds, "D-H": dh[:4]})
        with self.assertRaises(ValueError):
            compare({"D-S": np.array([1.0, np.nan]), "D-H": np.array([1.0, 2.0])})

    def test_seed_pairs_secondary_summary_and_plots(self):
        ts_p, es_p = make_seed_pairs("pilot", 128)
        self.assertEqual((int(ts_p[0]), int(ts_p[-1])), (12_000_000, 12_000_127))
        self.assertEqual((int(es_p[0]), int(es_p[-1])), (13_000_000, 13_000_127))

        ts_c, es_c = make_seed_pairs("confirm", 256)
        self.assertEqual((int(ts_c[0]), int(ts_c[-1])), (14_000_000, 14_000_255))
        self.assertEqual((int(es_c[0]), int(es_c[-1])), (15_000_000, 15_000_255))

        ts_d, es_d = make_seed_pairs("dry", 2)
        self.assertEqual(ts_d.tolist(), [16_000_000, 16_000_001])
        self.assertEqual(es_d.tolist(), [17_000_000, 17_000_001])

        fake = {
            "action": np.array([[0, 4, -1], [1, 4, 0]]),
            "alive": np.array([[True, False, False], [True, True, True]]),
            "seen_here": np.array([[False, False, False], [False, True, False]]),
            "eaten": np.array([[0.0, 0.0, 0.0], [0.0, 3.0, 0.0]]),
            "clipped": np.array([[1, 0, 0], [0, 2, 1]]),
        }
        np.testing.assert_array_equal(both_contexts(fake), [False, True])
        np.testing.assert_array_equal(both_contexts(fake, steps=2), [False, True])
        per_pair, summary = summarize_rollout(fake, snapshot_steps=2)
        self.assertEqual(summary["died"], 1)
        self.assertEqual(summary["never_ate"], 1)
        self.assertEqual(summary["clipped_14_total"], 3)
        self.assertEqual(summary["clipped_total"], 4)
        self.assertEqual(summary["both_contexts_14_count"], 1)
        self.assertEqual(summary["alive_at_14"], 1)
        np.testing.assert_array_equal(per_pair["misses"], [1, 0])

        stats = compare({"D-S": np.array([3.0, 0.0, -3.0, 3.0]), "D-H": np.array([0.0, 3.0, 0.0, 3.0])})
        vec = summarize_vector(np.array([1.2, 1.5, 1.8]))
        arms_summary = {
            arm: {
                "w14": {"wA": vec, "wB": vec, "diff": vec},
                "probes": {
                    "empty_approach": vec,
                    "empty_eat": vec,
                    "occupied_approach": vec,
                    "occupied_eat": vec,
                },
            }
            for arm in ("S", "H", "D")
        }
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "intake.png"
            p2 = Path(tmp) / "weights_probes.png"
            plot_sharing(stats, "pilot", 4, p1)
            plot_secondary(arms_summary, "pilot", 4, p2)
            self.assertGreater(p1.stat().st_size, 0)
            self.assertGreater(p2.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
