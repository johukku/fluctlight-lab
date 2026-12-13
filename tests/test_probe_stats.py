import json
import unittest
import numpy as np
from fluctlight.probe_stats import probe_scores, intervals

class TestProbeStats(unittest.TestCase):
    def test_orientation_and_perfect(self):
        s = probe_scores([[0.5] * 4, [1.0, 0.0, 0.0, 1.0]], [[0.9, 0.1, 0.2, 0.8], [1.0, 0.0, 0.0, 1.0]])
        np.testing.assert_allclose(s["initial"], [0.25, 0.0])
        np.testing.assert_allclose(s["final"], [0.025, 0.0])
        np.testing.assert_allclose(s["gain"], [0.225, 0.0])
        np.testing.assert_allclose(s["right"], [0.8, 1.0])
        np.testing.assert_allclose(s["left"], [0.6, 1.0])
        np.testing.assert_allclose(s["interaction"], [0.7, 1.0])
        np.testing.assert_allclose(s["both"], [1.0, 1.0])
        rev = probe_scores([[0.5] * 4], [[0.0, 1.0, 1.0, 0.0]])
        np.testing.assert_allclose([rev["right"][0], rev["left"][0], rev["interaction"][0], rev["both"][0]], [-1.0, -1.0, -1.0, 0.0])

    def test_ties_and_intervals(self):
        s = probe_scores([[0.5] * 4] * 3, [[0.6, 0.6, 0.2, 0.8], [0.2, 0.8, 0.5, 0.5], [0.5] * 4])
        np.testing.assert_allclose(s["both"], [0.0, 0.0, 0.0])
        res = intervals({"x": [-1.0, 0.0, 2.0], "y": [1.0, 0.0, -2.0]})
        self.assertEqual((res["x"]["n"], res["x"]["positive"], res["x"]["tied"], res["x"]["negative"]), (3, 1, 1, 1))
        self.assertAlmostEqual(res["x"]["sd"], float(np.std([-1.0, 0.0, 2.0], ddof=1)))
        self.assertAlmostEqual(res["x"]["ci95"][0], -res["y"]["ci95"][1])
        self.assertAlmostEqual(res["x"]["ci9875"][0], -res["y"]["ci9875"][1])
        json.dumps(res)

    def test_invalid_inputs(self):
        for b, a in [([[1, 0, 0, 1]], [[1, 0, 0, 1]] * 2), ([[1, 0, 0]], [[1, 0, 0]]), ([[np.nan, 0, 0, 1]], [[1, 0, 0, 1]])]:
            with self.assertRaises(ValueError):
                probe_scores(b, a)
        for bad in [{}, {"a": [1.0]}, {"a": [1.0, 2.0], "b": [1.0, 2.0, 3.0]}, {"a": [1.0, np.inf]}]:
            with self.assertRaises(ValueError):
                intervals(bad)
