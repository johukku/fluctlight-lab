"""Experiment 14. Physical fees, information boundaries and paired denominators."""
import os
import unittest

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import numpy as np

from fluctlight.cue_reference import check_batch
from fluctlight.cue_stats import design, inputs, paired_looks, probe
from fluctlight.models.paid_cue import MODES, rollout

jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)


def simulate(data, mode="learn", world="signal"):
    args = data["target"], data[world], data["noise"]
    res = jax.device_get(jax.vmap(lambda a,b,c: rollout(a,b,c,mode))(*args))
    check_batch(*args, mode, res)
    return res


class PaidCue(unittest.TestCase):
    def test_modes_and_corruptions(self):
        data = inputs("dry", 2)
        data["noise"][:, 0] = [40., 40.]
        data["target"][:, 0] = [-1, 1]
        data["signal"][:, 0] = [-1, 1]
        for mode in MODES:
            r = simulate(data, mode)
            np.testing.assert_array_equal(r["eaten"][:, 0], [0, 3])
            np.testing.assert_array_equal(r["spent"], 1.125 if mode in ("free","direct") else 1.6875)
            seen = [0, 0] if mode in ("direct","blind") else [-1, 1]
            np.testing.assert_array_equal(r["seen"][:, 0], seen)
            for key in ("body", "seen", "weights", "p_look", "food_total"):
                bad = dict(r)
                bad[key] = r[key] + 1
                with self.assertRaises(AssertionError):
                    check_batch(data["target"], data["signal"], data["noise"], mode, bad)

    def test_no_information_leak(self):
        data = inputs("pilot", 8)
        data["noise"][:, :3, 0] = 40.
        a = simulate(data)
        data["signal"][:, 2] *= -1
        b = simulate(data)
        for key in a:
            np.testing.assert_array_equal(a[key][:, :2], b[key][:, :2])
        for key in ("look","p_look"):
            np.testing.assert_array_equal(a[key][:, 2], b[key][:, 2])
        self.assertTrue(np.any(a["p_right"][:, 2] != b["p_right"][:, 2]))
        data["target"][:, 2] *= -1
        c = simulate(data)
        for key in ("look","p_look","seen","side","p_right"):
            np.testing.assert_array_equal(b[key][:, 2], c[key][:, 2])
        self.assertTrue(np.all(b["eaten"][:, 2] != c["eaten"][:, 2]))

    def test_death_during_observation(self):
        data = inputs("pilot", 2)
        data["target"].fill(-1)
        data["noise"].fill(40.)
        # 3 three-step rooms, then 2 two-step rooms, then a 2-step room = 13 steps.
        data["noise"][:, 3:6, 0] = -40.
        res = simulate(data)
        np.testing.assert_array_equal(res["look"][:, 6], 1)
        np.testing.assert_array_equal(res["extra"][:, 6], .125)
        np.testing.assert_array_equal(res["side"][:, 6:], -1)
        np.testing.assert_array_equal(res["spent"][:, 7:], 0)
        np.testing.assert_array_equal(res["spent"].sum(1), 8)
        np.testing.assert_array_equal(res["seen"][:, 6:], 0)

    def test_common_and_probe(self):
        a, b = np.ones((2,32), int), np.zeros((2,32), int)
        b[0, 5:] = -1
        common, diff = paired_looks(a,b)
        np.testing.assert_array_equal(common.sum(1), [5,32])
        np.testing.assert_array_equal(diff.sum(1), [5,32])
        w = np.array([[0., 0., 1.], [1., 0., -1.], [1., 5., 0.]])
        np.testing.assert_allclose(probe(w,np.array([1,-1,1])), [.73105858,.73105858,.5])
        self.assertEqual(design([0,1])["n"],512)
        self.assertEqual(design([1,20])["n"],2048)
        self.assertTrue(design([1,40])["precision_shortfall"])
