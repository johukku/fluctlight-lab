import unittest

import jax
import numpy as np

from fluctlight.models import forager as f
from fluctlight.forager_reference import check_numpy

jax.config.update("jax_default_matmul_precision", "highest")


class TestTransferRollout(unittest.TestCase):
    def setUp(self):
        self.food = np.zeros((16, 16), dtype=np.float32)
        self.food[8, 9] = 3
        self.noise = np.zeros((24, 5), dtype=np.float32)
        self.noise[:, 2] = .1
        self.v = np.asarray(f.initial_weights("reflex"))

    def test_initial_reflex_and_snapshot(self):
        ordinary = f.rollout(self.food, self.noise, "reflex")
        clone = f.rollout(self.food, self.noise, "reflex", eval_weights=self.v)
        for key in ordinary:
            np.testing.assert_array_equal(clone[key], ordinary[key])
        w = self.v.copy()
        w[3] = 3
        result = f.rollout(self.food, self.noise, "reflex", eval_weights=w)
        self.assertNotEqual(result["action"][0], clone["action"][0])
        self.assertFalse(result["alive"][-1])
        self.assertTrue(np.all(result["weights"] == w))
        check_numpy(self.food, self.noise, jax.device_get(result), False, False, eval_weights=w)

    def test_no_import_to_learning_or_combined_intervention(self):
        for arm, opts in (("learn", {}), ("reflex", {"reflex_scale": 2}),
                          ("reflex", {"cut_empty": True}), ("reflex", {"observer_holdout": True})):
            with self.assertRaises(ValueError):
                f.rollout(self.food, self.noise, arm, eval_weights=self.v, **opts)
        with self.assertRaises(ValueError):
            f.rollout(self.food, self.noise, "reflex", eval_weights=self.v[:5])
        with self.assertRaises(ValueError):
            check_numpy(self.food, self.noise, {}, True, False, eval_weights=self.v)
