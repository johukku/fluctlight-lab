"""Guard row coverage and exact initial agreement on the interrupted batch layout."""
import sys
from pathlib import Path
import unittest

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import exp12_nutrient as exp

jax.config.update("jax_default_matmul_precision", "highest")


class TestNutrientResume(unittest.TestCase):
    def test_partition(self):
        for n in range(256, 2049, 64):
            slices = list(exp.batch_slices(n))
            self.assertTrue(all(128 <= s.stop-s.start <= 256 for s in slices))
            np.testing.assert_array_equal(np.concatenate([np.arange(n)[s] for s in slices]), np.arange(n))

    def test_saved_and_resized_batches(self):
        data = exp.inputs("dry", 320, 2)
        fixed = []
        for sl in [slice(0, 256), slice(256, 320)]:
            fixed.append(jax.device_get(exp.batch(data["train_labels"][sl],
                                                  data["train_noise"][sl], 1, "F", None)))
        original = {k: np.concatenate([r[k] for r in fixed]) for k in fixed[0]}
        f, _ = exp.run_cell(data, "train", 1, "F", saved=original)
        d, _ = exp.run_cell(data, "train", 1, "D")
        for key in ("p_eat", "action", "consumed", "here"):
            np.testing.assert_array_equal(f[key][:, 0], d[key][:, 0])
        original["action"][0, 0] = -1
        with self.assertRaises(AssertionError):
            exp.run_cell(data, "train", 1, "F", saved=original)
