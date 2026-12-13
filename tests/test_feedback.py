import unittest
import jax
import jax.numpy as jnp
import numpy as np
from fluctlight.models import forager as f

jax.config.update("jax_default_matmul_precision", "highest")

W0 = np.array([1.5, 2.5, -3.0, 0.0, 0.0, 0.0], dtype=np.float32)


def make_food(coords=()):
    food = np.zeros((16, 16), dtype=np.float32)
    for r, c in coords:
        food[r, c] = 3.0
    return jnp.asarray(food, dtype=jnp.float32)


class TestForagerRollout(unittest.TestCase):
    def test_reflex_scale_and_initial_p_eat(self):
        food = make_food([(8, 9)])
        noise = jnp.zeros((10, 5), dtype=jnp.float32)
        out = f.rollout(food, noise, "reflex", reflex_scale=2.0)
        np.testing.assert_allclose(out["weights"], np.broadcast_to(2.0 * W0, (10, 6)), atol=1e-6)
        np.testing.assert_array_equal(out["clipped"], 0)
        self.assertAlmostEqual(float(out["p_eat"][0]), 1.0 / (np.exp(3.0) + 4.0), places=5)

    def test_replay_forced_modulator_matches_learn(self):
        rng = np.random.default_rng(0)
        food = make_food([(8, 8), (8, 9), (7, 8)])
        noise = jnp.asarray(rng.normal(0.0, 0.3, (20, 5)), dtype=jnp.float32)
        a = f.rollout(food, noise, "learn")
        b = f.rollout(food, noise, "learn", forced_modulator=a["modulator"])
        np.testing.assert_array_equal(np.asarray(a["action"]), np.asarray(b["action"]))
        np.testing.assert_allclose(np.asarray(a["weights"]), np.asarray(b["weights"]), atol=5e-5, rtol=0.0)

    def test_zero_modulator_matches_reflex_and_stops_after_death(self):
        T = 80
        food = make_food([(8, 8)])
        noise = jnp.zeros((T, 5), dtype=jnp.float32)
        zeros = jnp.zeros((T,), dtype=jnp.float32)
        lrn = f.rollout(food, noise, "learn", forced_modulator=zeros)
        rfx = f.rollout(food, noise, "reflex")
        np.testing.assert_allclose(np.asarray(lrn["weights"]), np.broadcast_to(W0, (T, 6)), atol=1e-6)
        np.testing.assert_array_equal(np.asarray(lrn["action"]), np.asarray(rfx["action"]))
        alive = np.asarray(lrn["alive"], dtype=bool)
        # alive is post-action. The death step is still an active step.
        dead = np.r_[False, ~alive[:-1]]
        self.assertNotEqual(int(lrn["action"][np.flatnonzero(~alive)[0]]), -1)
        self.assertTrue(alive[0] and np.any(dead))
        bl = np.asarray(lrn["baseline"])
        self.assertTrue(np.any(np.diff(bl[alive]) != 0.0))
        np.testing.assert_array_equal(np.asarray(lrn["action"])[dead], -1)
        np.testing.assert_array_equal(np.asarray(lrn["modulator"])[dead], 0.0)
        if dead.sum() > 1:
            np.testing.assert_allclose(np.diff(bl[dead]), 0.0, atol=1e-6)

    def test_constant_modulator_keeps_first_action_changes_update(self):
        food = make_food([(8, 9)])
        noise = jnp.zeros((5, 5), dtype=jnp.float32)
        r0 = f.rollout(food, noise, "learn", forced_modulator=jnp.zeros((5,), dtype=jnp.float32))
        r1 = f.rollout(food, noise, "learn", forced_modulator=jnp.full((5,), 0.5, dtype=jnp.float32))
        self.assertEqual(int(r0["action"][0]), int(r1["action"][0]))
        self.assertAlmostEqual(float(r0["p_eat"][0]), float(r1["p_eat"][0]), places=6)
        self.assertFalse(np.allclose(np.asarray(r0["weights"][0]), np.asarray(r1["weights"][0])))

    def test_invalid_shapes_and_reflex_injection_raise(self):
        food = make_food([(8, 8)])
        noise = jnp.zeros((6, 5), dtype=jnp.float32)
        with self.assertRaises(ValueError):
            f.rollout(jnp.zeros((8, 8), dtype=jnp.float32), noise, "learn")
        with self.assertRaises(ValueError):
            f.rollout(food, jnp.zeros((6, 4), dtype=jnp.float32), "learn")
        with self.assertRaises(ValueError):
            f.rollout(food, noise, "learn", forced_modulator=jnp.zeros((5,), dtype=jnp.float32))
        with self.assertRaises(ValueError):
            f.rollout(food, noise, "reflex", forced_modulator=jnp.zeros((6,), dtype=jnp.float32))


if __name__ == "__main__":
    unittest.main()
