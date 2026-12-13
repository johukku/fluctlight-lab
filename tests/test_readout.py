import unittest

import jax
import jax.numpy as jnp
import numpy as np

from fluctlight.forager_reference import check_numpy
from fluctlight.models import forager as f

jax.config.update("jax_default_matmul_precision", "highest")


class ReadoutTest(unittest.TestCase):
    def test_intercept_on_empty_cell_only(self):
        w = f.initial_weights("learn").at[3].set(-1.25)
        for here, cut, intercept in [(0, True, 0), (3, True, -1.25), (0, False, -1.25)]:
            expected = w.at[3].set(intercept)
            np.testing.assert_array_equal(f._readout(w, jnp.float32(here), cut), expected)

    def test_writes_continue_and_food_restores_readout(self):
        food = jnp.zeros((16, 16)).at[8, 9].set(3)
        # Two misses, step right onto food, then eat. All choices forced by noise.
        noise = jnp.eye(5)[jnp.array([4, 4, 1, 4])] * 20
        r = jax.device_get(f.rollout(food, noise, "learn", cut_empty=True))
        self.assertLess(r["weights"][0, 3], 0)
        self.assertLess(r["weights"][1, 3], r["weights"][0, 3])
        np.testing.assert_array_equal(r["action"], [4, 4, 1, 4])
        self.assertEqual(r["eaten"][3], 3)
        # Empty cells keep the learned response to adjacent food, with no intercept.
        w = r["weights"][0]
        h = 1 - r["body"][0] / 10
        self.assertAlmostEqual(r["p_eat"][1], 1 / (4 + np.exp(w[0] + h*w[4] + .2*w[5])), places=6)
        w = r["weights"][2]
        h = 1 - r["body"][2] / 10
        z = w[1] + w[3] + h*w[4] + .2*w[5]
        self.assertAlmostEqual(r["p_eat"][3], 1 / (1 + 4*np.exp(-z)), places=6)
        check_numpy(food, noise, r, True, True)

    def test_refill_and_death(self):
        food = jnp.zeros((16, 16))
        noise = jnp.zeros((18, 5))
        r = jax.device_get(f.rollout(food, noise, "learn", cut_empty=True))
        self.assertEqual(r["body"][13], 0.125)
        self.assertTrue(r["alive"][13])
        self.assertFalse(r["alive"][14])
        check_numpy(food, noise, r, True, True)
