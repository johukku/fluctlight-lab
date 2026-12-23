"""Hand-counted tests for the first comparison against an older example."""
import unittest

import numpy as np

from fluctlight.scoring_stats import CELLS, KEYS, UNIT, classify, contrasts, judge, sizing


class ScoringDecisions(unittest.TestCase):
    def test_counts(self):
        cols = {f"{name}_K{i}": np.zeros(2, dtype=int) for name in CELLS for i in (2,3)}
        cols["rule_save_on_K2"] += [6,1]
        cols["rule_old_on_K3"] += [4,4]
        cols["rule_train_on_K2"] += [3,5]
        v = contrasts(cols)
        for key, counts in zip(KEYS, ([2,-3], [1,-1], [1,-2], [3,-4]), strict=True):
            np.testing.assert_array_equal(v[key], UNIT*np.array(counts))

    def test_point_masses_never_pass(self):
        x = np.full(32, 2*UNIT)
        j = judge(dict(A=x, B=x*0, D=x, G=x))
        self.assertFalse(j["criterion_met"])
        self.assertEqual(j["primary"]["A"]["verdict"], "inconclusive")
        self.assertEqual(j["primary"]["A"]["band"], "inconclusive")
        self.assertEqual(j["primary"]["B"]["band"], "inconclusive")

    def test_zero_is_compatible_with_equivalence_and_threshold_is_open(self):
        self.assertEqual(classify(-.1,.1,[-.2,.2],False), ("inconclusive","inside"))
        self.assertEqual(classify(1,2,[UNIT,2],False), ("positive","inconclusive"))
        self.assertEqual(classify(-2,-1,[-2,-1],False), ("negative","below"))
        self.assertEqual(classify(1,2,[-.2,2],False), ("inconclusive","inconclusive"))

    def test_size_caps(self):
        for scale, expected in ((0,8192),(100,18432)):
            self.assertEqual(sizing({k:np.array([0.,scale]) for k in KEYS})["n"], expected)
