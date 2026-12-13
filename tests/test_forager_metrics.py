import unittest
import numpy as np
from fluctlight.forager_metrics import per_world, paired_stats


class TestForagerMetrics(unittest.TestCase):
    def test_per_world_death_and_zero_denom(self):
        res = {
            "action": np.array([[4, 4, -1], [4, 0, 4]]),
            "alive": np.array([[True, False, False], [True, True, True]]),
            "seen_here": np.array([[False, False, False], [True, True, True]]),
            "eaten": np.array([[0.0, 0.0, 5.0], [1.5, 0.0, 2.0]]),
        }
        out = per_world(res)
        self.assertEqual(set(out), {"intake", "empty_steps", "misses", "miss_rate", "ever_ate", "survived"})
        np.testing.assert_allclose(out["intake"], [0.0, 3.5])
        np.testing.assert_array_equal(out["empty_steps"], [2, 0])
        np.testing.assert_array_equal(out["misses"], [2, 0])
        self.assertAlmostEqual(out["miss_rate"][0], 1.0)
        self.assertTrue(np.isnan(out["miss_rate"][1]))
        np.testing.assert_array_equal(out["ever_ate"], [0, 1])
        np.testing.assert_array_equal(out["survived"], [0, 1])

    def test_per_world_consistency(self):
        base = {"action": np.array([[0, 0]]), "alive": np.array([[False, False]]), "seen_here": np.array([[False, False]]), "eaten": np.array([[0.0, 0.0]])}
        with self.assertRaises(ValueError):
            per_world(base)
        with self.assertRaises(ValueError):
            per_world(dict(base, action=np.array([[0, -1]]), alive=np.array([[False, True]])))

    def test_paired_stats(self):
        self.assertEqual(paired_stats([np.nan]), {"n": 0, "mean": None, "sd": None, "median": None, "positive": 0, "tied": 0, "negative": 0, "ci95": None})
        s1 = paired_stats([2.0, np.nan])
        self.assertEqual((s1["n"], s1["mean"], s1["sd"], s1["ci95"], s1["positive"]), (1, 2.0, None, None, 1))
        vals = np.array([-1.0, 0.0, 2.0, 3.0])
        s = paired_stats(np.append(vals, np.nan))
        self.assertEqual((s["n"], s["positive"], s["tied"], s["negative"]), (4, 2, 1, 1))
        self.assertAlmostEqual(s["mean"], 1.0)
        self.assertAlmostEqual(s["sd"], float(np.std(vals, ddof=1)))
        self.assertAlmostEqual(s["median"], 1.0)
        ref = np.quantile(vals[np.random.default_rng(671203).integers(0, 4, size=(10000, 4))].mean(axis=1), [0.025, 0.975])
        self.assertIsInstance(s["ci95"], list)
        np.testing.assert_allclose(s["ci95"], ref)


if __name__ == "__main__":
    unittest.main()
