"""Hand checks for the single change in experiment 26."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from fluctlight.models import forgetting as m
from fluctlight import settlement_stats as st

jax.config.update("jax_default_matmul_precision", "highest")


class TestSettlement(unittest.TestCase):
    def test_projection(self):
        for q in (-.4, .4, 0.):
            b = jnp.array([.4, -.2, -.1])
            a = b + q*jnp.array([1., -.2, -.8])
            result, d = m.settlement_update(a, b, q != 0, True)
            self.assertAlmostEqual(float(result[0]-result[2]), .5, places=6)
            self.assertAlmostEqual(float(jax.nn.softmax(result)[1]), float(jax.nn.softmax(a)[1]), places=6)
            self.assertFalse(bool(d["proposal_clip"]))
            self.assertEqual(float(result[1]), float(a[1]))
            self.assertEqual(np.sign(float(d["adjusted"][0]-d["ordinary"][0])), -np.sign(q))
            unchanged, _ = m.settlement_update(a, b, q != 0, False)
            np.testing.assert_array_equal(unchanged, a)

    def test_simple_average_does_not_hold_probability(self):
        a, b = jnp.array([-1., 0., 1.]), jnp.zeros(3)
        r, d = m.settlement_update(a, b, True, True)
        self.assertAlmostEqual(float(jax.nn.softmax(a)[1]), 1/(1+np.e+1/np.e), places=6)
        self.assertGreater(abs(float(d["ordinary"][1])-1/3), .08)
        self.assertAlmostEqual(float(r[0]), np.log(np.cosh(1)), places=6)

    def test_out_of_range_reported(self):
        a = jnp.array([16., 0., 16.])
        b = jnp.array([15., 0., 0.])
        r, d = m.settlement_update(a, b, True, True)
        self.assertTrue(bool(d["proposal_clip"]))
        self.assertEqual(float(r[0]), 16.)
        self.assertGreater(float(d["odds_gap"]), .69)
        np.testing.assert_array_equal(d["adjusted"], jax.nn.softmax(r))

    def test_project_before_clipping_and_measure_after(self):
        b = jnp.array([0., 15., 0.])
        a, _, clips, ok, raw = m.learn_with_raw(b, jnp.array([10.8, 0., 0.]), 0., 1., 0.)
        self.assertTrue(bool(ok))
        self.assertEqual(int(clips), 1)
        self.assertEqual(float(a[0]), 16.)
        r, d = m.settlement_update(raw, b, True, True)
        expected = np.logaddexp(16.2, 0.)-np.log(2.)
        np.testing.assert_allclose(r, [expected, 15., expected], atol=2e-6)
        self.assertFalse(bool(d["proposal_clip"]))
        self.assertGreater(float(d["direct"][0]), 16.)
        self.assertGreater(float(d["px_gap"]), .03)
        np.testing.assert_array_equal(d["ordinary"], jax.nn.softmax(a))
        np.testing.assert_array_equal(d["adjusted"], jax.nn.softmax(r))
        unchanged, _ = m.settlement_update(raw, b, False, True)
        np.testing.assert_array_equal(unchanged, a)

    def test_life_passes_raw_proposal_on_saturation(self):
        # Artificial scale to hit the guard in two slots. Force X then P.
        z = dict(rule=jnp.int32(1), early=jnp.ones(8), exam=jnp.ones(1),
                 v=jnp.ones((2, 1)), z=jnp.ones(2), turn=jnp.ones(2),
                 coin=jnp.zeros((1, 2)), hint=jnp.ones(1),
                 noise=jnp.array([[0., 10., 0.], [10., 0., 0.]]))
        cfg = m.way(task=m.FREE, points=m.LATER, beta=512.)
        end, r = m.life(z, {key: jnp.asarray(value) for key, value in cfg.items()}, True)
        np.testing.assert_array_equal(r["g"], [m.ERASE, m.LESSON])
        self.assertGreater(int(r["clipped"][1]), 0)
        np.testing.assert_allclose(r["direct"][1], 1.5*cfg["beta"]*r["q"][1]*r["trace"][1],
                                   rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(r["adjusted"][1], jax.nn.softmax(end["w"][0]), atol=1e-6)

    def test_mid_and_terminal(self):
        g = np.array([[1, 1, 2, 0, 1], [0, 2, 0, 2, 2], [1, 2, 1, 2, 1]])
        b, t = st.blanks(g)
        np.testing.assert_array_equal(b.sum(1), [4, 0, 5])
        np.testing.assert_array_equal(t.sum(1), [1, 0, 5])
        np.testing.assert_array_equal((b & ~t).sum(1), [3, 0, 0])

    def test_payments(self):
        # A single known positive sign. X twice, rest, practice, final X.
        g = np.broadcast_to([1, 1, 2, 0, 1], (1, 6, 5)).copy()
        g[0, 5] = 0
        z = dict(rule=np.ones(1), early=np.ones((1, 8)), z=np.ones((1, 5)),
                 v=np.ones((1, 5, 1)), noise=np.zeros((1, 5, 3)))
        for v in (1, -1):
            z["v"][0, 0] = v
            r = st.reference(z, g)
            a = 1-.75**8
            f = ((v-a)**2-1)/3
            np.testing.assert_allclose(r["q"][0, 0], [0, 0, 0, f, 0])
            np.testing.assert_allclose(r["point"][0, 1], [0, 0, 0, f+7/48, 0])
            self.assertAlmostEqual(r["point"][0, 2, 0], f)

    def test_pair_direction_and_bounds(self):
        r = dict(E=np.array([[.6, .5]]), lessons=np.array([[1, 4]]),
                 middle=np.array([[6, 3]]), blank=np.array([[7, 7]]))
        np.testing.assert_allclose(st.differences(r), [[.1, 3., 3., 0.]])
        self.assertEqual(st.size(np.zeros((2, 4)))["units"], 8192)
        self.assertEqual(st.size(np.eye(4)*200)["units"], 16384)
        # A constant column cannot be used as a positive result.
        self.assertTrue(all(row["verdict"] == "hold" for row in st.table(np.ones((5, 4))*4)))
