import unittest

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")

from fluctlight.models import forager as f

W0 = np.array([1.5, 2.5, -3.0, 0.0, 0.0, 0.0], dtype=np.float32)
EXPECTED_KEYS = {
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


def _features_np(food3, wall3, body, reserve):
    h = max(0.0, 1.0 - float(body) / 10.0)
    s = float(np.clip(float(reserve) / 10.0, 0.0, 1.0))
    adj = ((0, 1), (1, 2), (2, 1), (1, 0))
    rows = []
    for r, c_idx in adj:
        m = float(food3[r, c_idx]) / 3.0
        w = 1.0 if bool(wall3[r, c_idx]) else 0.0
        rows.append([m, 0.0, w, 0.0, h * m, s * m])
    c = float(food3[1, 1]) / 3.0
    rows.append([0.0, c, 0.0, 1.0, h * c, s * c])
    return np.asarray(rows, dtype=np.float32)


def _softmax_np(logits):
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _right_food():
    return jnp.zeros((16, 16), dtype=jnp.float32).at[8, 9].set(3.0)


class TestForager(unittest.TestCase):
    def test_right_eat_and_blind_reflex(self):
        food = _right_food()
        noise = jnp.zeros((2, 5), dtype=jnp.float32)

        reflex = f.rollout(food, noise, "reflex")
        learn = f.rollout(food, noise, "learn")
        blind = f.rollout(food, noise, "blind")

        self.assertEqual(set(reflex.keys()), EXPECTED_KEYS)
        for k, v in reflex.items():
            expected_shape = (2, 6) if k == "weights" else (2,)
            self.assertEqual(tuple(v.shape), expected_shape, msg=k)

        np.testing.assert_array_equal(np.asarray(reflex["action"]), [1, 4])
        np.testing.assert_array_equal(np.asarray(learn["action"]), [1, 4])
        self.assertEqual(int(blind["action"][0]), 0)
        np.testing.assert_allclose(np.asarray(reflex["weights"]), np.tile(W0, (2, 1)), atol=1e-6)

    def test_first_two_steps_match_numpy_reference(self):
        food = _right_food()
        noise = jnp.zeros((2, 5), dtype=jnp.float32)
        out = f.rollout(food, noise, "learn")

        w = W0.copy()
        e = np.zeros(6, dtype=np.float32)
        baseline = 0.0
        body = 6.0
        reserve = 2.0
        wall3 = np.zeros((3, 3), dtype=bool)

        patches = [
            np.array([[0, 0, 0], [0, 0, 3], [0, 0, 0]], dtype=np.float32),
            np.array([[0, 0, 0], [0, 3, 0], [0, 0, 0]], dtype=np.float32),
        ]

        for t, food3 in enumerate(patches):
            x_ref = _features_np(food3, wall3, body, reserve)
            x_jax = f.features(
                jnp.asarray(food3, dtype=jnp.float32),
                jnp.asarray(wall3, dtype=jnp.bool_),
                jnp.float32(body),
                jnp.float32(reserve),
            )
            np.testing.assert_allclose(np.asarray(x_jax), x_ref, atol=1e-6)

            logits = x_ref @ w
            probs = _softmax_np(logits)
            act = int(np.argmax(logits))
            onehot = np.eye(5, dtype=np.float32)[act]
            e = 0.8 * e + x_ref.T @ (onehot - probs)

            body_new = float(out["body"][t])
            reserve_new = float(out["reserve"][t])
            d_old = max(0.0, 1.0 - body / 10.0) ** 2
            d_new = max(0.0, 1.0 - body_new / 10.0) ** 2
            reward = d_old - d_new
            mod = reward - baseline
            baseline = baseline + 0.1 * mod
            w = np.clip(w + 1.5 * mod * e, -4.0, 4.0)

            self.assertEqual(int(out["action"][t]), act)
            self.assertAlmostEqual(float(out["reward"][t]), reward, places=5)
            self.assertAlmostEqual(float(out["modulator"][t]), mod, places=5)
            self.assertAlmostEqual(float(out["baseline"][t]), baseline, places=5)
            np.testing.assert_allclose(np.asarray(out["weights"][t]), w, atol=1e-5)

            body, reserve = body_new, reserve_new

    def test_out_of_view_food_does_not_affect_initial_step(self):
        food_a = _right_food()
        food_b = food_a.at[0, 0].set(3.0).at[8, 11].set(3.0).at[15, 15].set(3.0)
        noise = jnp.zeros((2, 5), dtype=jnp.float32)

        out_a = f.rollout(food_a, noise, "learn")
        out_b = f.rollout(food_b, noise, "learn")

        np.testing.assert_array_equal(np.asarray(out_a["action"]), np.asarray(out_b["action"]))
        np.testing.assert_allclose(np.asarray(out_a["modulator"]), np.asarray(out_b["modulator"]), atol=1e-6)
        np.testing.assert_allclose(np.asarray(out_a["weights"]), np.asarray(out_b["weights"]), atol=1e-6)

    def test_learning_stops_after_death(self):
        food = jnp.zeros((16, 16), dtype=jnp.float32)
        noise = jnp.zeros((25, 5), dtype=jnp.float32)
        out = f.rollout(food, noise, "learn")

        alive = np.asarray(out["alive"], dtype=bool)
        self.assertFalse(np.all(alive))
        first_dead = int(np.argmax(~alive))
        self.assertLess(first_dead, 24)

        post_actions = np.asarray(out["action"])[first_dead + 1 :]
        np.testing.assert_array_equal(post_actions, np.full_like(post_actions, -1))

        weights = np.asarray(out["weights"])
        dead_w = weights[first_dead]
        np.testing.assert_allclose(
            weights[first_dead + 1 :],
            np.tile(dead_w, (len(weights) - first_dead - 1, 1)),
            atol=1e-6,
        )

    def test_no_body_and_instant_arms(self):
        food = _right_food()
        noise = jnp.zeros((3, 5), dtype=jnp.float32)

        learn = f.rollout(food, noise, "learn")
        no_body = f.rollout(food, noise, "no_body")
        instant = f.rollout(food, noise, "instant")

        np.testing.assert_allclose(np.asarray(no_body["weights"])[:, 4:], 0.0, atol=1e-6)
        self.assertFalse(np.allclose(np.asarray(instant["weights"]), np.asarray(learn["weights"]), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
