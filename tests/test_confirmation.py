import unittest
import numpy as np
from fluctlight.confirmation import compare_intake


class TestCompareIntake(unittest.TestCase):
    def test_mean_signs_and_intervals(self):
        intake = {
            "A": np.array([1.0, 2.0, 3.0, 4.0]), "B": np.array([2.0, 2.0, 2.0, 4.0]),
            "C": np.array([3.0, 2.0, 4.0, 3.0]), "D": np.array([1.0, 1.0, 1.0, 1.0]),
        }
        res = compare_intake(intake)
        self.assertEqual(set(res), {"C-A", "C-B", "C-D", "B-A", "D-A"})
        ca, cb = res["C-A"], res["C-B"]
        self.assertEqual((ca["n"], ca["positive"], ca["tied"], ca["negative"]), (4, 2, 1, 1))
        self.assertAlmostEqual(ca["mean"], 0.5)
        self.assertIsNone(ca["ci_family"])
        self.assertIsNotNone(ca["p_t"])
        self.assertLessEqual(cb["ci_family"][0], cb["ci95"][0])
        self.assertGreaterEqual(cb["ci_family"][1], cb["ci95"][1])

    def test_all_tied(self):
        v = np.array([5.0, 5.0, 5.0])
        ca = compare_intake({"A": v, "B": v, "C": v, "D": v})["C-A"]
        self.assertEqual((ca["mean"], ca["sd"], ca["positive"], ca["tied"], ca["negative"]), (0.0, 0.0, 0, 3, 0))
        self.assertIsNone(ca["p_t"])
        self.assertEqual(ca["ci95"], (0.0, 0.0))

    def test_invalid_inputs(self):
        ok = {"A": [1.0, 2.0], "B": [1.0, 2.0], "C": [1.0, 2.0], "D": [1.0, 2.0]}
        bad = [
            {"A": [1.0, 2.0], "B": [1.0, 2.0], "C": [1.0, 2.0]},
            {**ok, "D": [1.0, 2.0, 3.0]},
            {k: [1.0] for k in ok},
            {**ok, "A": [1.0, np.nan]},
            {**ok, "B": [1.0, np.inf]},
            {**ok, "C": [[1.0, 2.0]]},
        ]
        for case in bad:
            with self.assertRaises(ValueError):
                compare_intake(case)


class TestDonors(unittest.TestCase):
    def test_same_age_skip_dead_and_keep_last_signal(self):
        from fluctlight.donors import assemble_donors

        def fake(seeds, steps):
            ages = np.arange(steps)
            j = (np.asarray(seeds) - 1_000_000) // 1024
            live = ages < np.array([2, 1, 4])[j, None]
            reward = (j[:, None] + 1) * live
            mod = live * ((j[:, None] + 1) * 0.9**ages)
            return np.where(live, 4, -1), mod, reward, live | ~live

        m, src, lengths = assemble_donors(2, 4, fake, limit=3)
        np.testing.assert_array_equal(lengths, [[2, 1, 4]] * 2)
        np.testing.assert_array_equal(src[0], [1000000, 1000000, 1002048, 1002048])
        np.testing.assert_array_equal(src[1], src[0] + 1)
        np.testing.assert_allclose(m[0], [1., .9, 2.43, 2.187], rtol=1e-6)
        with self.assertRaises(RuntimeError):
            assemble_donors(2, 4, fake, limit=2)
