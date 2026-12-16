"""Unit, regression, invariance, and reference tests for experiment 12."""
from __future__ import annotations

import math
import unittest

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)

from fluctlight.models import forager as f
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
SHARED_GAIN_KEYS = (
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
)
SHARED_EVAL_KEYS = tuple(k for k in SHARED_GAIN_KEYS if k != "raw_weights")
SWAP_D = np.array([6, 7, 2, 3, 8, 9, 0, 1, 4, 5], dtype=np.int32)


def _to_np(res: dict) -> dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in res.items()}


def _run_single(
    labels: np.ndarray,
    noise: np.ndarray,
    nutrient: int,
    arm: str,
    *,
    eval_weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    return _to_np(nut.rollout(labels, noise, nutrient, arm, eval_weights=eval_weights))


def _run_batch(
    labels_b: np.ndarray,
    noise_b: np.ndarray,
    nutrient: int,
    arm: str,
    *,
    eval_weights_b: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    l_j = jnp.asarray(labels_b, dtype=jnp.int32)
    n_j = jnp.asarray(noise_b, dtype=jnp.float32)
    if eval_weights_b is None:
        fn = jax.jit(jax.vmap(lambda l, n: nut.rollout(l, n, nutrient, arm)))
        return _to_np(fn(l_j, n_j))
    ew_j = jnp.asarray(eval_weights_b, dtype=jnp.float32)
    fn = jax.jit(
        jax.vmap(lambda l, n, ew: nut.rollout(l, n, nutrient, arm, eval_weights=ew))
    )
    return _to_np(fn(l_j, n_j, ew_j))


def _swap_labels(arr: np.ndarray) -> np.ndarray:
    return np.where(arr == 1, 2, np.where(arr == 2, 1, arr)).astype(np.int32)


def _make_mixed_world(
    seed: int, steps: int, prob_a: float = 0.15, prob_b: float = 0.15
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    u = rng.random((16, 16))
    labels = np.where(u < prob_a, 1, np.where(u < prob_a + prob_b, 2, 0)).astype(np.int32)
    labels[8, 8] = 0
    noise = rng.gumbel(size=(steps, 5)).astype(np.float32)
    return labels, noise


def _softmax_f32(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted).astype(np.float32)
    return (exps / np.sum(exps)).astype(np.float32)


def _as_batch(res: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v[None, ...] for k, v in res.items()}


class TestNutrientModel(unittest.TestCase):
    def test_keys_dtypes_validation_and_initial_probability_match(self):
        labels, noise = _make_mixed_world(1201, 4)
        int32_keys = {"action", "y", "x", "clipped", "here", "consumed"}
        bool_keys = {"alive", "finite"}

        for arm in ("F", "S", "D"):
            res = _run_single(labels, noise, 1, arm)
            self.assertEqual(set(res.keys()), REQUIRED_KEYS)
            dim = 10 if arm == "D" else 6
            for key, arr in res.items():
                expected_shape = (4, dim) if key in ("weights", "raw_weights") else (4,)
                self.assertEqual(arr.shape, expected_shape, msg=f"{arm}/{key}")
                if key in int32_keys:
                    self.assertEqual(arr.dtype, np.int32, msg=f"{arm}/{key}")
                elif key in bool_keys:
                    self.assertEqual(arr.dtype, np.bool_, msg=f"{arm}/{key}")
                else:
                    self.assertEqual(arr.dtype, np.float32, msg=f"{arm}/{key}")

        # Argument validation.
        for bad_arm in ("X", "", "eval", 1):
            with self.assertRaises(ValueError):
                nut.rollout(labels, noise, 1, bad_arm)  # type: ignore[arg-type]
        for bad_nut in (0, 3, True, False, 1.0, "1"):
            with self.assertRaises(ValueError):
                nut.rollout(labels, noise, bad_nut, "D")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            nut.rollout(np.zeros((8, 8), dtype=np.int32), noise, 1, "D")
        with self.assertRaises(ValueError):
            nut.rollout(np.zeros((16, 16), dtype=np.float32), noise, 1, "D")
        with self.assertRaises(ValueError):
            nut.rollout(labels, np.zeros((4, 4), dtype=np.float32), 1, "D")
        with self.assertRaises(ValueError):
            nut.rollout(labels, noise, 1, "F", eval_weights=np.zeros(10, dtype=np.float32))
        with self.assertRaises(ValueError):
            nut.rollout(labels, noise, 1, "S", eval_weights=np.zeros(10, dtype=np.float32))
        with self.assertRaises(ValueError):
            nut.rollout(labels, noise, 1, "D", eval_weights=np.zeros(6, dtype=np.float32))

        # Initial t=0 probabilities and actions must match identically across F, S, and D.
        exp_m = math.exp(1.5)
        exp_c = math.exp(2.5)
        scenes = [
            ([(8, 8, 1), (8, 9, 2)], exp_c / (exp_c + exp_m + 3.0)),
            (
                [(8, 8, 2), (7, 8, 1), (8, 9, 2), (9, 8, 1), (8, 7, 2)],
                exp_c / (exp_c + 4.0 * exp_m),
            ),
            ([], 0.2),
        ]
        n1 = np.random.default_rng(1202).gumbel(size=(1, 5)).astype(np.float32)
        compare_keys = (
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
            "p_eat",
            "here",
            "consumed",
        )
        for placements, expected_p_eat in scenes:
            grid = np.zeros((16, 16), dtype=np.int32)
            for r, c, val in placements:
                grid[r, c] = val
            for nutrient in (1, 2):
                rf = _run_single(grid, n1, nutrient, "F")
                rs = _run_single(grid, n1, nutrient, "S")
                rd = _run_single(grid, n1, nutrient, "D")
                for res in (rf, rs, rd):
                    self.assertAlmostEqual(float(res["p_eat"][0]), expected_p_eat, places=6)
                for key in compare_keys:
                    np.testing.assert_array_equal(rs[key][0], rf[key][0], err_msg=f"S!=F {key}")
                    np.testing.assert_array_equal(rd[key][0], rf[key][0], err_msg=f"D!=F {key}")

    def test_non_nutrient_erased_on_eat(self):
        labels = np.zeros((16, 16), dtype=np.int32)
        labels[8, 8] = 2  # non-nutrient when nutrient=1
        labels[8, 9] = 1  # nutrient
        noise = np.zeros((4, 5), dtype=np.float32)
        noise[0, 4] = 50.0  # EAT non-nutrient at (8,8)
        noise[1, 4] = 50.0  # EAT again at now-cleared (8,8)
        noise[2, 1] = 50.0  # RIGHT to (8,9)
        noise[3, 4] = 50.0  # EAT nutrient at (8,9)

        p_eat_with_here = math.exp(2.5) / (math.exp(2.5) + math.exp(1.5) + 3.0)
        p_eat_cleared = 1.0 / (math.exp(1.5) + 4.0)

        for arm in ("F", "S", "D"):
            res = _run_single(labels, noise, 1, arm)
            np.testing.assert_array_equal(res["action"], [4, 4, 1, 4])
            np.testing.assert_array_equal(res["here"], [2, 0, 0, 1])
            np.testing.assert_array_equal(res["consumed"], [2, 0, 0, 1])
            np.testing.assert_array_equal(res["eaten"], [0.0, 0.0, 0.0, 3.0])
            np.testing.assert_array_equal(res["food_total"], [3.0, 3.0, 3.0, 0.0])
            np.testing.assert_array_equal(res["body"], [5.4375, 4.875, 4.3125, 6.75])
            np.testing.assert_array_equal(res["reserve"], [2.0, 2.0, 2.0, 2.0])
            if arm == "F":
                self.assertAlmostEqual(float(res["p_eat"][0]), p_eat_with_here, places=6)
                self.assertAlmostEqual(float(res["p_eat"][1]), p_eat_cleared, places=6)
                self.assertLess(float(res["p_eat"][1]), float(res["p_eat"][0]))

            err = check_batch(labels[None], noise[None], 1, arm, _as_batch(res))
            self.assertLessEqual(err, 5e-5)

    def test_nutrient_mapping_invariance_until_consumption(self):
        # Crafted trajectory: sees A and B, tries EAT on empty (8,8), moves over B cells,
        # and only consumes a labeled cell at t=4.
        labels = np.zeros((16, 16), dtype=np.int32)
        labels[7, 8] = 1
        labels[8, 9] = 2
        labels[9, 8] = 2
        labels[8, 7] = 1
        labels[7, 9] = 2
        labels[8, 10] = 1
        noise = np.zeros((6, 5), dtype=np.float32)
        noise[0, 4] = 50.0  # EAT on empty (8,8) -> consumed=0
        noise[1, 1] = 50.0  # RIGHT to (8,9) (label=2)
        noise[2, 0] = 50.0  # UP to (7,9) (label=2)
        noise[3, 2] = 50.0  # DOWN to (8,9) (label=2)
        noise[4, 4] = 50.0  # EAT label=2 at (8,9) -> first consumption

        non_food_keys = tuple(k for k in REQUIRED_KEYS if k != "food_total")
        for arm in ("F", "S", "D"):
            r1 = _run_single(labels, noise, 1, arm)
            r2 = _run_single(labels, noise, 2, arm)

            np.testing.assert_array_equal(r1["consumed"][:4], 0)
            self.assertEqual(int(r1["consumed"][4]), 2)
            for key in non_food_keys:
                np.testing.assert_array_equal(
                    r1[key][:4], r2[key][:4], err_msg=f"{arm}/{key} leaked before consumption"
                )
            for key in ("action", "p_eat", "here", "consumed"):
                np.testing.assert_array_equal(r1[key][4], r2[key][4], err_msg=f"{arm}/{key}@t=4")
            self.assertEqual(float(r1["eaten"][4]), 0.0)
            self.assertEqual(float(r2["eaten"][4]), 3.0)
            self.assertAlmostEqual(float(r2["body"][4] - r1["body"][4]), 3.0, places=6)
            if arm in ("S", "D"):
                self.assertFalse(np.array_equal(r1["weights"][4], r2["weights"][4]))

        # Stochastic mixed world: identical up to first non-empty consumption.
        rand_labels, rand_noise = _make_mixed_world(1203, 16, prob_a=0.25, prob_b=0.25)
        for arm in ("F", "S", "D"):
            r1 = _run_single(rand_labels, rand_noise, 1, arm)
            r2 = _run_single(rand_labels, rand_noise, 2, arm)
            idx = np.flatnonzero(r1["consumed"] > 0)
            t_first = int(idx[0]) if idx.size > 0 else 16
            for key in non_food_keys:
                np.testing.assert_array_equal(
                    r1[key][:t_first], r2[key][:t_first], err_msg=f"stoch {arm}/{key}"
                )
            if t_first < 16:
                for key in ("action", "p_eat", "here", "consumed"):
                    np.testing.assert_array_equal(r1[key][t_first], r2[key][t_first])

    def test_label_and_nutrient_swap_symmetry(self):
        labels = np.zeros((16, 16), dtype=np.int32)
        labels[8, 9] = 1
        labels[7, 9] = 2
        labels[7, 10] = 1
        labels[8, 10] = 2
        labels[8, 7] = 2
        labels_swapped = _swap_labels(labels)

        noise = np.zeros((6, 5), dtype=np.float32)
        noise[0, 1] = 4.0  # RIGHT to (8,9)
        noise[1, 4] = 4.0  # EAT (8,9)
        noise[2, 0] = 4.0  # UP to (7,9)
        noise[3, 4] = 4.0  # EAT (7,9)
        noise[4, 1] = 4.0  # RIGHT to (7,10)
        noise[5, 4] = 4.0  # EAT (7,10)

        for arm in ("F", "S"):
            r1 = _run_single(labels, noise, 1, arm)
            r2 = _run_single(labels_swapped, noise, 2, arm)
            for key in REQUIRED_KEYS - {"here", "consumed"}:
                np.testing.assert_array_equal(r2[key], r1[key], err_msg=f"{arm}/{key}")
            np.testing.assert_array_equal(r2["here"], _swap_labels(r1["here"]))
            np.testing.assert_array_equal(r2["consumed"], _swap_labels(r1["consumed"]))

        # D learning symmetry: A/B weight slots swap by SWAP_D.
        rd1 = _run_single(labels, noise, 1, "D")
        rd2 = _run_single(labels_swapped, noise, 2, "D")
        for key in (
            "action",
            "y",
            "x",
            "alive",
            "body",
            "reserve",
            "eaten",
            "spent",
            "food_total",
            "clipped",
            "finite",
        ):
            np.testing.assert_array_equal(rd2[key], rd1[key], err_msg=f"D/{key}")
        np.testing.assert_array_equal(rd2["here"], _swap_labels(rd1["here"]))
        np.testing.assert_array_equal(rd2["consumed"], _swap_labels(rd1["consumed"]))
        for key in ("reward", "modulator", "baseline", "trace_max", "p_eat"):
            np.testing.assert_allclose(rd2[key], rd1[key], atol=1e-5, err_msg=f"D/{key}")
        np.testing.assert_allclose(rd2["weights"], rd1["weights"][:, SWAP_D], atol=1e-5)
        np.testing.assert_allclose(rd2["raw_weights"], rd1["raw_weights"][:, SWAP_D], atol=1e-5)

        # Asymmetric frozen eval_weights on D also respect simultaneous label+nutrient+weight swap.
        w_eval = np.array([2.2, 3.1, -2.5, 0.4, 0.6, -0.3, -1.1, 0.8, -0.5, 0.7], dtype=np.float32)
        re1 = _run_single(labels, noise, 1, "D", eval_weights=w_eval)
        re2 = _run_single(labels_swapped, noise, 2, "D", eval_weights=w_eval[SWAP_D])
        np.testing.assert_array_equal(re2["action"], re1["action"])
        np.testing.assert_array_equal(re2["eaten"], re1["eaten"])
        np.testing.assert_allclose(re2["p_eat"], re1["p_eat"], atol=1e-5)
        np.testing.assert_array_equal(re2["weights"], re1["weights"][:, SWAP_D])

    def test_single_species_regression_against_legacy_forager(self):
        rng1 = np.random.default_rng(1205)
        labels1 = (rng1.random((16, 16)) < 0.25).astype(np.int32)
        labels1[8, 8] = 0
        noise1 = rng1.gumbel(size=(24, 5)).astype(np.float32)

        rng2 = np.random.default_rng(1206)
        labels2 = ((rng2.random((16, 16)) < 0.25) * 2).astype(np.int32)
        labels2[8, 8] = 0
        noise2 = rng2.gumbel(size=(24, 5)).astype(np.float32)

        empty_labels = np.zeros((16, 16), dtype=np.int32)
        empty_noise = np.random.default_rng(1207).gumbel(size=(20, 5)).astype(np.float32)

        w_eval = np.array([2.1, 2.7, -3.2, -0.3, 0.4, -0.2], dtype=np.float32)

        for labels, noise, nutrient in (
            (labels1, noise1, 1),
            (labels2, noise2, 2),
            (empty_labels, empty_noise, 1),
        ):
            food = np.where(labels == nutrient, 3.0, 0.0).astype(np.float32)

            rf = _run_single(labels, noise, nutrient, "F")
            ref_f = _to_np(f.rollout_gain(food, noise, gain=1.0, learn=False, weight_clip=16.0))
            for key in SHARED_GAIN_KEYS:
                np.testing.assert_array_equal(rf[key], ref_f[key], err_msg=f"F!=forager {key}")

            rs = _run_single(labels, noise, nutrient, "S")
            ref_s = _to_np(f.rollout_gain(food, noise, gain=1.0, learn=True, weight_clip=16.0))
            for key in SHARED_GAIN_KEYS:
                np.testing.assert_array_equal(rs[key], ref_s[key], err_msg=f"S!=forager {key}")

            ref_ev = _to_np(f.rollout(food, noise, "reflex", eval_weights=w_eval))
            for arm in ("F", "S"):
                rev = _run_single(labels, noise, nutrient, arm, eval_weights=w_eval)
                for key in SHARED_EVAL_KEYS:
                    np.testing.assert_array_equal(
                        rev[key], ref_ev[key], err_msg=f"eval {arm}!=forager {key}"
                    )

    def test_d_update_hand_calculation_clip_and_eval_freeze_reset(self):
        # 3-step hand calculation for D: move right to A, eat A (seeing B right), move right to B.
        labels = np.zeros((16, 16), dtype=np.int32)
        labels[8, 9] = 1
        labels[8, 10] = 2
        noise = np.zeros((3, 5), dtype=np.float32)
        res_d = _run_single(labels, noise, 1, "D")

        np.testing.assert_array_equal(res_d["action"], [1, 4, 1])
        np.testing.assert_array_equal(res_d["y"], [8, 8, 8])
        np.testing.assert_array_equal(res_d["x"], [9, 9, 10])
        np.testing.assert_array_equal(res_d["here"], [0, 1, 0])
        np.testing.assert_array_equal(res_d["consumed"], [0, 1, 0])
        np.testing.assert_array_equal(res_d["eaten"], [0.0, 3.0, 0.0])
        np.testing.assert_array_equal(res_d["food_total"], [3.0, 0.0, 0.0])

        f32 = np.float32
        w = np.array([1.5, 2.5, -3.0, 0.0, 0.0, 0.0, 1.5, 2.5, 0.0, 0.0], dtype=f32)
        trace = np.zeros(10, dtype=f32)
        base = f32(0.0)
        body = f32(6.0)
        reserve = f32(2.0)

        # (here_label, right_label, expected_act, eats_nutrient)
        steps_spec = [
            (0, 1, 1, False),
            (1, 2, 4, True),
            (0, 2, 1, False),
        ]
        for t, (here_l, right_l, exp_act, eats_nut) in enumerate(steps_spec):
            h = max(f32(0.0), f32(1.0) - body / f32(10.0))
            s = min(f32(1.0), reserve / f32(10.0))
            X = np.zeros((5, 10), dtype=f32)
            if right_l == 1:
                X[1, [0, 4, 5]] = [f32(1.0), h, s]
            elif right_l == 2:
                X[1, [6, 8, 9]] = [f32(1.0), h, s]
            X[4, 3] = f32(1.0)
            if here_l == 1:
                X[4, [1, 4, 5]] = [f32(1.0), h, s]
            elif here_l == 2:
                X[4, [7, 8, 9]] = [f32(1.0), h, s]

            logits = (X @ w).astype(f32)
            probs = _softmax_f32(logits)
            act = int(np.argmax(logits))
            self.assertEqual(act, exp_act)

            new_body = f32(body + (f32(3.0) if eats_nut else f32(0.0)) - f32(0.5625))
            d_old = f32(h * h)
            next_h = max(f32(0.0), f32(1.0) - new_body / f32(10.0))
            d_new = f32(next_h * next_h)
            reward = f32(d_old - d_new)
            mod = f32(reward - base)
            base = f32(base + f32(0.1) * mod)

            onehot = np.zeros(5, dtype=f32)
            onehot[act] = f32(1.0)
            trace = (f32(0.8) * trace + X.T @ (onehot - probs)).astype(f32)
            raw_w = (w + (f32(1.5) * mod) * trace).astype(f32)
            w = np.clip(raw_w, f32(-16.0), f32(16.0)).astype(f32)
            body = new_body

            self.assertAlmostEqual(float(res_d["p_eat"][t]), float(probs[4]), places=5)
            self.assertAlmostEqual(float(res_d["reward"][t]), float(reward), places=5)
            self.assertAlmostEqual(float(res_d["modulator"][t]), float(mod), places=5)
            self.assertAlmostEqual(float(res_d["baseline"][t]), float(base), places=5)
            self.assertAlmostEqual(float(res_d["trace_max"][t]), float(np.max(np.abs(trace))), places=5)
            np.testing.assert_allclose(res_d["weights"][t], w, atol=1e-5)
            np.testing.assert_allclose(res_d["raw_weights"][t], raw_w, atol=1e-5)

        # Pre-update baseline check: mod_t == reward_t - baseline_{t-1}.
        prev_base = np.concatenate([[0.0], res_d["baseline"][:-1]])
        np.testing.assert_allclose(res_d["modulator"], res_d["reward"] - prev_base, atol=1e-6)

        # Feature isolation checks on D:
        # t=0 saw no B -> B weights stay strictly at initial values; cB stays 2.5 throughout.
        np.testing.assert_array_equal(res_d["weights"][0, 6:10], [1.5, 2.5, 0.0, 0.0])
        np.testing.assert_array_equal(res_d["weights"][:, 7], 2.5)
        self.assertGreater(float(res_d["weights"][1, 0]), float(res_d["weights"][0, 0]))
        self.assertGreater(float(res_d["weights"][1, 1]), 2.5)
        self.assertLess(float(res_d["weights"][1, 6]), 1.5)

        # Clip bound is ±16, not ±4: wall-push trajectory crosses -4 on w[2] with clipped=0.
        self.assertEqual(nut.WEIGHT_CLIP, 16.0)
        wall_labels = np.zeros((16, 16), dtype=np.int32)
        wall_labels[1, 8] = 1
        wall_noise = np.zeros((22, 5), dtype=np.float32)
        wall_noise[:, 0] = 20.0
        wall_noise[7, 0] = 0.0
        wall_noise[7, 4] = 20.0
        for arm in ("S", "D"):
            rw = _run_single(wall_labels, wall_noise, 1, arm)
            self.assertLess(float(np.min(rw["weights"][:, 2])), -4.0)
            self.assertEqual(int(rw["clipped"].sum()), 0)

        # Evaluation freeze and fresh reset (B=6, S=2, baseline=0, trace=0) for F, S, D.
        eval_labels = np.zeros((16, 16), dtype=np.int32)
        eval_labels[7, 8] = 1
        eval_labels[8, 9] = 2
        eval_noise = np.zeros((3, 5), dtype=np.float32)

        w_pref_a = np.array([4.0, 4.0, -18.0, 0.0, 0.0, 0.0, -4.0, -4.0, 0.0, 0.0], dtype=f32)
        w_pref_b = w_pref_a[SWAP_D].copy()
        w_s_snap = np.array([2.4, 3.2, -18.0, -0.5, 0.3, -0.1], dtype=f32)

        ev_a = _run_single(eval_labels, eval_noise, 1, "D", eval_weights=w_pref_a)
        ev_b = _run_single(eval_labels, eval_noise, 1, "D", eval_weights=w_pref_b)
        self.assertEqual(int(ev_a["action"][0]), 0)  # UP toward A
        self.assertEqual(int(ev_a["action"][1]), 4)  # EAT A
        self.assertEqual(float(ev_a["eaten"][1]), 3.0)
        self.assertEqual(int(ev_b["action"][0]), 1)  # RIGHT toward B
        self.assertEqual(int(ev_b["action"][1]), 4)  # EAT B
        self.assertEqual(float(ev_b["eaten"][1]), 0.0)
        self.assertEqual(int(ev_b["consumed"][1]), 2)

        # Verify reset of body/reserve, baseline=0, trace=0, and complete freeze (including |w|>16).
        self.assertEqual(float(ev_a["body"][0]), 5.4375)
        self.assertEqual(float(ev_a["reserve"][0]), 2.0)
        self.assertAlmostEqual(float(ev_a["modulator"][0]), float(ev_a["reward"][0]), places=6)
        self.assertAlmostEqual(float(ev_a["baseline"][0]), 0.1 * float(ev_a["reward"][0]), places=6)
        p0 = _softmax_f32(np.array([4.0, -4.0, 0.0, 0.0, 0.0], dtype=f32))
        self.assertAlmostEqual(float(ev_a["trace_max"][0]), float(1.0 - p0[0]), places=5)

        for arm, w_ev, ev_res in (
            ("D", w_pref_a, ev_a),
            ("D", w_pref_b, ev_b),
            ("S", w_s_snap, _run_single(eval_labels, eval_noise, 1, "S", eval_weights=w_s_snap)),
            ("F", w_s_snap, _run_single(eval_labels, eval_noise, 1, "F", eval_weights=w_s_snap)),
        ):
            np.testing.assert_array_equal(ev_res["weights"], np.tile(w_ev, (3, 1)))
            np.testing.assert_array_equal(ev_res["raw_weights"], np.tile(w_ev, (3, 1)))
            np.testing.assert_array_equal(ev_res["clipped"], 0)
            err = check_batch(
                eval_labels[None], eval_noise[None], 1, arm, _as_batch(ev_res), eval_weights=w_ev[None]
            )
            self.assertLessEqual(err, 5e-5)

    def test_death_step_and_post_death_freeze(self):
        labels = np.zeros((16, 16), dtype=np.int32)
        labels[0, 0] = 1  # unreachable nutrient -> food_total stays 3.0
        labels[8, 7] = 2  # non-nutrient cell where the agent lands on its death step
        noise = np.zeros((20, 5), dtype=np.float32)
        noise[:14, 4] = 50.0  # t=0..13: stay at empty (8,8), starve down to B=0.125
        noise[14, 3] = 50.0   # t=14 (death step): move LEFT to (8,7) with label=2
        noise[15:, 4] = 50.0  # t=15..19 (post-death): remain dead on label=2 cell

        eval_w_d = np.array([1.2, 2.4, -2.8, 0.3, 0.1, -0.2, 0.9, 1.8, -0.1, 0.2], dtype=np.float32)
        cases = [
            ("F", None),
            ("S", None),
            ("D", None),
            ("D", eval_w_d),
        ]
        for arm, ew in cases:
            res = _run_single(labels, noise, 1, arm, eval_weights=ew)

            self.assertTrue(bool(res["alive"][13]))
            self.assertEqual(float(res["body"][13]), 0.125)
            self.assertEqual(float(res["reserve"][13]), 0.0)

            # Death step (index 14).
            self.assertFalse(bool(res["alive"][14]))
            self.assertEqual(int(res["action"][14]), 3)
            self.assertEqual(int(res["y"][14]), 8)
            self.assertEqual(int(res["x"][14]), 7)
            self.assertEqual(float(res["body"][14]), 0.0)
            self.assertEqual(float(res["reserve"][14]), 0.0)
            self.assertEqual(float(res["spent"][14]), 0.125)
            self.assertEqual(float(res["food_total"][14]), 3.0)
            if arm in ("S", "D") and ew is None:
                self.assertFalse(np.array_equal(res["weights"][14], res["weights"][13]))

            # Post-death steps (t >= 15): strict freeze and zero step-local changes.
            np.testing.assert_array_equal(res["action"][15:], -1)
            np.testing.assert_array_equal(res["y"][15:], 8)
            np.testing.assert_array_equal(res["x"][15:], 7)
            np.testing.assert_array_equal(res["alive"][15:], False)
            np.testing.assert_array_equal(res["body"][15:], 0.0)
            np.testing.assert_array_equal(res["reserve"][15:], 0.0)
            np.testing.assert_array_equal(res["eaten"][15:], 0.0)
            np.testing.assert_array_equal(res["spent"][15:], 0.0)
            np.testing.assert_array_equal(res["food_total"][15:], 3.0)
            np.testing.assert_array_equal(res["reward"][15:], 0.0)
            np.testing.assert_array_equal(res["modulator"][15:], 0.0)
            np.testing.assert_array_equal(res["clipped"][15:], 0)
            np.testing.assert_array_equal(res["trace_max"][15:], 0.0)
            np.testing.assert_array_equal(res["p_eat"][15:], 0.0)
            # Even while resting on labels[8,7]==2, post-death here and consumed must be 0.
            np.testing.assert_array_equal(res["here"][15:], 0)
            np.testing.assert_array_equal(res["consumed"][15:], 0)
            np.testing.assert_array_equal(res["weights"][15:], np.tile(res["weights"][14], (5, 1)))
            np.testing.assert_array_equal(
                res["raw_weights"][15:], np.tile(res["weights"][14], (5, 1))
            )
            np.testing.assert_array_equal(res["baseline"][15:], res["baseline"][14])

            ew_b = None if ew is None else ew[None]
            err = check_batch(labels[None], noise[None], 1, arm, _as_batch(res), eval_weights=ew_b)
            self.assertLessEqual(err, 5e-5)

    def test_noninterference_future_noise_distant_labels_and_batch(self):
        labels_a = np.zeros((16, 16), dtype=np.int32)
        labels_a[8, 9] = 1
        labels_a[7, 8] = 2

        labels_b = labels_a.copy()
        labels_b[0, 0] = 1
        labels_b[0, 15] = 2
        labels_b[8, 12] = 1
        labels_b[15, 15] = 2

        noise = np.random.default_rng(1208).gumbel(size=(5, 5)).astype(np.float32)
        noise_future = noise.copy()
        noise_future[2:] = np.array(
            [
                [6.0, -5.0, 2.0, 0.0, 1.0],
                [-2.0, 3.0, 4.0, 1.0, -1.0],
                [1.0, 2.0, -4.0, 5.0, 0.0],
            ],
            dtype=np.float32,
        )

        eval_w_d = np.array([1.8, 2.1, -3.0, 0.2, 0.1, -0.1, 0.7, 1.4, 0.2, -0.2], dtype=np.float32)
        non_food_keys = tuple(k for k in REQUIRED_KEYS if k != "food_total")

        for arm, ew in (("F", None), ("S", None), ("D", None), ("D", eval_w_d)):
            for nutrient in (1, 2):
                # Distant labels outside 2-step 3x3 reachable cone cannot affect t=0,1.
                ra = _run_single(labels_a, noise[:2], nutrient, arm, eval_weights=ew)
                rb = _run_single(labels_b, noise[:2], nutrient, arm, eval_weights=ew)
                for key in non_food_keys:
                    np.testing.assert_array_equal(
                        ra[key], rb[key], err_msg=f"distant leak {arm}/nut={nutrient}/{key}"
                    )

                # Future noise at t>=2 cannot affect t=0,1.
                r1 = _run_single(labels_a, noise, nutrient, arm, eval_weights=ew)
                r2 = _run_single(labels_a, noise_future, nutrient, arm, eval_weights=ew)
                for key in REQUIRED_KEYS:
                    np.testing.assert_array_equal(
                        r1[key][:2], r2[key][:2], err_msg=f"future leak {arm}/nut={nutrient}/{key}"
                    )

        # Vmap batch isolation: changing row 1 does not alter row 0.
        other_labels, other_noise = _make_mixed_world(1209, 5, prob_a=0.3, prob_b=0.3)
        b_mix = _run_batch(
            np.stack([labels_a, other_labels]), np.stack([noise, other_noise]), 1, "D"
        )
        b_dup = _run_batch(
            np.stack([labels_a, labels_a]), np.stack([noise, noise]), 1, "D"
        )
        for key in REQUIRED_KEYS:
            np.testing.assert_array_equal(b_mix[key][0], b_dup[key][0], err_msg=f"batch leak {key}")


class TestNutrientReference(unittest.TestCase):
    def test_reference_positive_and_tampering_detection(self):
        # Batch of 4 diverse worlds (T=24): empty starvation, dense mixed, sparse mixed, forced eats.
        l0 = np.zeros((16, 16), dtype=np.int32)
        n0 = np.random.default_rng(1210).gumbel(size=(24, 5)).astype(np.float32)
        l1, n1 = _make_mixed_world(1211, 24, prob_a=0.20, prob_b=0.20)
        l2, n2 = _make_mixed_world(1212, 24, prob_a=0.10, prob_b=0.10)
        l3 = np.zeros((16, 16), dtype=np.int32)
        l3[8, 8] = 2
        l3[8, 9] = 1
        l3[7, 9] = 2
        n3 = np.random.default_rng(1213).gumbel(size=(24, 5)).astype(np.float32)
        n3[:5] = 0.0
        n3[0, 4] = 30.0  # EAT label=2 at (8,8)
        n3[1, 4] = 30.0  # repeat EAT cleared (8,8)
        n3[2, 1] = 30.0  # RIGHT to (8,9)
        n3[3, 4] = 30.0  # EAT label=1 at (8,9)
        n3[4, 4] = 30.0  # repeat EAT cleared (8,9)

        labels_b = np.stack([l0, l1, l2, l3], axis=0)
        noise_b = np.stack([n0, n1, n2, n3], axis=0)

        for arm in ("F", "S", "D"):
            for nutrient in (1, 2):
                res = _run_batch(labels_b, noise_b, nutrient, arm)
                err = check_batch(labels_b, noise_b, nutrient, arm, res)
                self.assertLessEqual(err, 5e-5, msg=f"{arm}/nut={nutrient}")

        # Batched eval_weights (including entries outside ±16 to verify no clipping in eval mode).
        rng_ew = np.random.default_rng(1214)
        ew6 = rng_ew.uniform(-2.0, 2.0, size=(4, 6)).astype(np.float32)
        ew6[0, 2] = -18.0
        ew10 = rng_ew.uniform(-2.0, 2.0, size=(4, 10)).astype(np.float32)
        ew10[1, 2] = -18.5
        for arm, ew_b in (("F", ew6), ("S", ew6), ("D", ew10)):
            res_ev = _run_batch(labels_b, noise_b, 1, arm, eval_weights_b=ew_b)
            err = check_batch(labels_b, noise_b, 1, arm, res_ev, eval_weights=ew_b)
            self.assertLessEqual(err, 5e-5, msg=f"eval {arm}")

        # Negative / tampering detection on valid D (nutrient=1) batch.
        res_d = _run_batch(labels_b, noise_b, 1, "D")
        res_s = _run_batch(labels_b, noise_b, 1, "S")
        res_d_ev = _run_batch(labels_b, noise_b, 1, "D", eval_weights_b=ew10)

        # Missing key & wrong shape.
        missing = {k: v.copy() for k, v in res_d.items() if k != "consumed"}
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "D", missing)

        bad_shape = {k: v.copy() for k, v in res_d.items()}
        bad_shape["weights"] = bad_shape["weights"][:, :, :6]
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "D", bad_shape)

        # NaN and finite=False.
        bad_nan = {k: v.copy() for k, v in res_d.items()}
        bad_nan["reward"][1, 0] = np.float32(np.nan)
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "D", bad_nan)

        bad_fin = {k: v.copy() for k, v in res_d.items()}
        bad_fin["finite"][1, 0] = False
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "D", bad_fin)

        # Shifted noise, wrong nutrient, wrong arm, swapped rows.
        with self.assertRaises(AssertionError):
            check_batch(labels_b, np.roll(noise_b, 1, axis=1), 1, "D", res_d)
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 2, "D", res_d)
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "F", res_s)

        swapped = {k: v.copy() for k, v in res_d.items()}
        for k in swapped:
            swapped[k][[1, 2]] = swapped[k][[2, 1]]
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "D", swapped)

        # Perturbed float fields on guaranteed-live step (world 1, t=2).
        for field in (
            "weights",
            "raw_weights",
            "baseline",
            "modulator",
            "reward",
            "p_eat",
            "trace_max",
        ):
            tampered = {k: v.copy() for k, v in res_d.items()}
            tampered[field][1, 2] = tampered[field][1, 2] + np.float32(1e-3)
            with self.assertRaises(AssertionError, msg=field):
                check_batch(labels_b, noise_b, 1, "D", tampered)

        # Tampered discrete/physics fields on live step (world 1, t=2).
        for field, mod_val in (
            ("action", 5),
            ("y", 16),
            ("x", 16),
            ("here", 3),
            ("consumed", 3),
        ):
            tampered = {k: v.copy() for k, v in res_d.items()}
            tampered[field][1, 2] = np.int32((int(tampered[field][1, 2]) + 1) % mod_val)
            with self.assertRaises(AssertionError, msg=field):
                check_batch(labels_b, noise_b, 1, "D", tampered)

        bad_clip = {k: v.copy() for k, v in res_d.items()}
        bad_clip["clipped"][1, 2] = np.int32(int(bad_clip["clipped"][1, 2]) + 1)
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "D", bad_clip)

        # Energy / food_total imbalance.
        bad_energy = {k: v.copy() for k, v in res_d.items()}
        bad_energy["food_total"][1, 0] = bad_energy["food_total"][1, 0] + np.float32(3.0)
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "D", bad_energy)

        # Shifted death time & post-death mutations on empty world 0 (dies at t=14).
        early_death = {k: v.copy() for k, v in res_d.items()}
        early_death["alive"][0, 13] = False
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "D", early_death)

        late_death = {k: v.copy() for k, v in res_d.items()}
        late_death["alive"][0, 14] = True
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "D", late_death)

        for field, val in (
            ("action", np.int32(0)),
            ("here", np.int32(1)),
            ("consumed", np.int32(1)),
            ("p_eat", np.float32(0.2)),
            ("food_total", np.float32(3.0)),
        ):
            dead_mut = {k: v.copy() for k, v in res_d.items()}
            dead_mut[field][0, 15] = val
            with self.assertRaises(AssertionError, msg=f"dead {field}"):
                check_batch(labels_b, noise_b, 1, "D", dead_mut)

        for field in ("weights", "raw_weights", "baseline"):
            dead_mut = {k: v.copy() for k, v in res_d.items()}
            dead_mut[field][0, 15] = dead_mut[field][0, 15] + np.float32(1e-4)
            with self.assertRaises(AssertionError, msg=f"dead {field}"):
                check_batch(labels_b, noise_b, 1, "D", dead_mut)

        # Duplicate consumption on cleared non-nutrient cell & duplicate eating on depleted nutrient.
        dup_non_nut = {k: v.copy() for k, v in res_d.items()}
        dup_non_nut["consumed"][3, 1] = np.int32(2)
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "D", dup_non_nut)

        dup_nut = {k: v.copy() for k, v in res_d.items()}
        dup_nut["eaten"][3, 4] = np.float32(3.0)
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "D", dup_nut)

        # Eval weight mutation.
        ev_mut = {k: v.copy() for k, v in res_d_ev.items()}
        ev_mut["weights"][1, 2, 0] = ev_mut["weights"][1, 2, 0] + np.float32(1e-5)
        with self.assertRaises(AssertionError):
            check_batch(labels_b, noise_b, 1, "D", ev_mut, eval_weights=ew10)

        # Invalid check_batch inputs raise ValueError.
        bad_labels = labels_b.copy()
        bad_labels[0, 0, 0] = 3
        with self.assertRaises(ValueError):
            check_batch(bad_labels, noise_b, 1, "D", res_d)
        with self.assertRaises(ValueError):
            check_batch(labels_b, noise_b, 3, "D", res_d)
        with self.assertRaises(ValueError):
            check_batch(labels_b, noise_b, 1, "X", res_d)
        bad_ew = ew10.copy()
        bad_ew[0, 0] = np.float32(np.nan)
        with self.assertRaises(ValueError):
            check_batch(labels_b, noise_b, 1, "D", res_d_ev, eval_weights=bad_ew)
        with self.assertRaises(ValueError):
            check_batch(labels_b, noise_b, 1, "D", res_d_ev, eval_weights=ew6)


if __name__ == "__main__":
    unittest.main()
