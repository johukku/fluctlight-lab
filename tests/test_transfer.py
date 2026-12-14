import json
import math
import unittest
import numpy as np

from fluctlight.transfer import compare, precision, project_weights


class TestTransfer(unittest.TestCase):
    def test_project_weights_values_clipping_and_dtypes(self):
        w = np.array(
            [
                [1.5, 2.5, -3.0, 0.0, 0.0, 0.0],
                [-1.5, -2.5, 3.0, 1.0, 2.0, 3.0],
                [3.0, 5.0, -6.0, 9.0, -4.0, 2.0],
            ],
            dtype=np.float32,
        )
        g, proj = project_weights(w)
        self.assertEqual(g.dtype, np.float64)
        self.assertEqual(proj.dtype, np.float32)
        self.assertEqual(g.shape, (3,))
        self.assertEqual(proj.shape, (3, 6))
        np.testing.assert_allclose(g, [1.0, 0.0, 4.0 / 3.0], rtol=1e-12, atol=1e-12)
        expected_proj = np.array(
            [
                [1.5, 2.5, -3.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [2.0, 10.0 / 3.0, -4.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(proj, expected_proj, rtol=1e-6, atol=1e-6)

    def test_project_weights_invalid(self):
        with self.assertRaises(ValueError):
            project_weights(np.zeros((2, 6), dtype=np.float64))
        with self.assertRaises(ValueError):
            project_weights(np.zeros((2, 5), dtype=np.float32))
        with self.assertRaises(ValueError):
            project_weights(np.zeros((6,), dtype=np.float32))
        bad = np.zeros((2, 6), dtype=np.float32)
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            project_weights(bad)
        bad[0, 0] = np.inf
        with self.assertRaises(ValueError):
            project_weights(bad)

    def test_precision_choice_and_cap(self):
        zeros = np.zeros((4, 8), dtype=np.float64)
        res1 = precision({"W-V": zeros, "W-G": zeros})
        self.assertEqual(res1["k"], 1)
        self.assertTrue(res1["adequate"])
        self.assertEqual(json.loads(json.dumps(res1)), res1)

        alt = np.tile([24.0, -24.0], (4, 4))
        res4 = precision({"W-V": zeros, "W-G": alt})
        self.assertEqual(res4["k"], 4)
        self.assertTrue(res4["adequate"])
        self.assertEqual(res4["details"]["W-G"]["between"], 0.0)
        self.assertGreater(res4["details"]["W-G"]["halfwidths"]["2"], 1.0)
        self.assertLessEqual(res4["details"]["W-G"]["halfwidths"]["4"], 1.0)

        large = np.tile([50.0, -50.0], (4, 4))
        res_cap = precision({"W-V": zeros, "W-G": large})
        self.assertEqual(res_cap["k"], 8)
        self.assertFalse(res_cap["adequate"])
        self.assertGreater(res_cap["details"]["W-G"]["halfwidths"]["8"], 1.0)

    def test_precision_invalid(self):
        valid = np.zeros((3, 8), dtype=np.float64)
        with self.assertRaises(ValueError):
            precision({"W-V": valid})
        with self.assertRaises(ValueError):
            precision({"W-V": np.zeros((1, 8)), "W-G": np.zeros((1, 8))})
        with self.assertRaises(ValueError):
            precision({"W-V": np.zeros((3, 4)), "W-G": np.zeros((3, 4))})
        with self.assertRaises(ValueError):
            precision({"W-V": valid, "W-G": valid[:2]})
        bad = valid.copy()
        bad[1, 2] = np.nan
        with self.assertRaises(ValueError):
            precision({"W-V": bad, "W-G": valid})

    def test_compare_stats_ties_k_averaging_and_ci(self):
        wv = np.array([[2.0, 0.0], [1.0, -1.0], [-3.0, 1.0], [0.0, 0.0]])
        wg = np.full((4, 2), 3.0)
        res = compare({"W-V": wv, "W-G": wg})
        self.assertEqual(json.loads(json.dumps(res)), res)

        self.assertAlmostEqual(res["W-V"]["mean"], 0.0)
        self.assertAlmostEqual(res["W-V"]["median"], 0.0)
        self.assertAlmostEqual(res["W-V"]["sd"], math.sqrt(2.0 / 3.0))
        self.assertEqual(res["W-V"]["positive"], 1)
        self.assertEqual(res["W-V"]["tied"], 2)
        self.assertEqual(res["W-V"]["negative"], 1)
        self.assertLessEqual(res["W-V"]["ci"][0], res["W-V"]["mean"])
        self.assertGreaterEqual(res["W-V"]["ci"][1], res["W-V"]["mean"])

        self.assertAlmostEqual(res["W-G"]["mean"], 3.0)
        self.assertAlmostEqual(res["W-G"]["sd"], 0.0)
        self.assertEqual(res["W-G"]["positive"], 4)
        self.assertEqual(res["W-G"]["tied"], 0)
        self.assertEqual(res["W-G"]["negative"], 0)
        self.assertEqual(res["W-G"]["ci"], [3.0, 3.0])

        res_k1 = compare({"W-V": wv.mean(axis=1, keepdims=True), "W-G": wg.mean(axis=1, keepdims=True)})
        self.assertEqual(res, res_k1)

        rng = np.random.default_rng(90917)
        row_means = wv.mean(axis=1)
        boots = np.concatenate(
            [row_means[rng.integers(0, 4, size=(200, 4))].mean(axis=1) for _ in range(100)]
        )
        expected_ci = np.percentile(boots, [1.25, 98.75], method="linear").tolist()
        self.assertEqual(res["W-V"]["ci"], expected_ci)

    def test_compare_invalid(self):
        valid = np.ones((3, 2), dtype=np.float64)
        with self.assertRaises(ValueError):
            compare({"W-V": valid})
        with self.assertRaises(ValueError):
            compare({"W-V": valid, "W-G": np.ones((4, 2))})
        with self.assertRaises(ValueError):
            compare({"W-V": np.ones((1, 2)), "W-G": np.ones((1, 2))})
        with self.assertRaises(ValueError):
            compare({"W-V": np.ones((3, 0)), "W-G": np.ones((3, 0))})
        bad = valid.copy()
        bad[0, 0] = np.inf
        with self.assertRaises(ValueError):
            compare({"W-V": bad, "W-G": valid})


if __name__ == "__main__":
    unittest.main()
