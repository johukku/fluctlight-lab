import unittest
from itertools import product

import numpy as np

from fluctlight.nutrient_stats import (
    PRIMARY, compare, convolution, design, inputs, match, unique,
)


class NutrientStatisticsTest(unittest.TestCase):
    def test_balance_and_sign(self):
        a = np.array([3, 6, 9])
        b = np.array([3, 0, 0])
        np.testing.assert_array_equal(match(a, b, a, b), 0)
        np.testing.assert_array_equal(match(a, b, b, a), a-b)
        np.testing.assert_array_equal(match(b, a, a, b), b-a)
        for bad in [np.nan, np.inf]:
            with self.assertRaises(ValueError):
                match([bad], [0], [0], [1])

    def test_lattice_and_degeneracy(self):
        x = np.array([-3., -1.5, 0., 1.5, 6.])
        full = np.sort(np.mean(list(product(x, repeat=len(x))), axis=1))
        q = np.array([.0125, .9875])
        np.testing.assert_allclose(convolution(x), full[np.ceil(len(full)*q).astype(int)-1])
        r = compare(x, -x)
        np.testing.assert_allclose(r[PRIMARY[0]]["ci"], -np.array(r[PRIMARY[1]]["ci"])[::-1])
        zeros = compare(np.zeros(4), np.full(4, 3.))
        for k in PRIMARY:
            self.assertTrue(zeros[k]["degenerate"])
            self.assertEqual(zeros[k]["verdict"], "inconclusive")
        with self.assertRaises(ValueError):
            convolution(np.array([0., 1.]))

    def test_sizing_and_input_duplicates(self):
        self.assertEqual(design([0, 0])["n"], 256)
        self.assertEqual(design([5., 3.])["n"], 512)
        self.assertEqual(design([5., 11.])["n"], 2048)
        self.assertTrue(design([5., 11.])["precision_shortfall"])
        data = inputs("dry", 2, 2)
        unique(data)
        for suffix in ("seed", "labels", "noise"):
            with self.assertRaises(ValueError):
                unique(dict(data, **{"eval_"+suffix: data["train_"+suffix]}))
