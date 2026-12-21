"""Hand-counted factorial contrasts for the experiment 17 decision rules."""
import unittest

import numpy as np

from fluctlight.adaptation_stats import CELLS, UNIT, contrasts, judge, sizing


def blank(study):
    return {f"{c}_{tag}{i}":np.zeros(2,int)
            for c in CELLS[study] for tag in "KU" for i in range(4)}


class Decisions(unittest.TestCase):
    def test_a_preserves_the_time_windows(self):
        t = blank("a")
        t["flat_K1"] += 1
        t["flip_U1"] += 2
        t["flip_K2"] += 5
        t["flip_K3"] += 1
        t["flip_U3"] += 2
        t["stop_K3"] += 2
        t["stay_K2"] += 3
        x = contrasts("a",t)
        for k,visits in dict(induction=6,adaptation=4,reversal=-2,interaction=1).items():
            np.testing.assert_array_equal(x[k],visits*UNIT)

    def test_b_threshold_is_stricter_than_positive(self):
        t = blank("b")
        t["rule_save_on_K2"] += 4
        t["rule_save_off_K3"] += 1
        t["rule_train_on_K3"] += 2
        values = contrasts("b",t)
        np.testing.assert_array_equal(values["order"],UNIT)
        n = 256
        x = np.resize([1.,2.],n)*UNIT
        self.assertTrue(judge("b",dict(save=x,train=x,order=x-x))["criterion_met"])
        self.assertFalse(judge("b",dict(save=x,train=x/2,order=x/2))["criterion_met"])
        self.assertEqual(sizing("b",dict(save=x,train=x,order=x-x))["n"],4096)
