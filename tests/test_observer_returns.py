"""Phase 1: observer checks and counterexamples, using no new worlds."""

import sys
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluctlight.models import forager, observer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_observer_returns as audit

jax.config.update("jax_default_matmul_precision", "highest")


class ReturnTest(unittest.TestCase):
    def test_cross_the_same_edge_twice(self):
        a, b, c = (8, 8), (9, 8), (8, 7)
        self.assertTrue(audit.returns(np.array([a, b, a, b]), 2))
        for path in ([a, b, a, c], [a, a, a, a], [a, b, b, a], [a, b, a]):
            self.assertFalse(audit.returns(np.array(path), len(path) - 2))

    def test_equal_directions_are_tied_for_any_policy_weights(self):
        # The fourth move has food. Varying hunger can affect that contrast.
        food = jnp.zeros((3, 3)).at[1, 0].set(3.0)
        w = jnp.array([0.1, 0.25, -0.25, -0.5, 2.0, 0.75])
        logits = []
        for b in (2.0, 8.0):
            x = forager.features(food, jnp.zeros_like(food), b, 2.0)
            np.testing.assert_array_equal(x[:3], jnp.zeros((3, 6)))
            z = x @ w
            np.testing.assert_allclose(jax.nn.softmax(z[:3]), np.full(3, 1 / 3))
            logits.append(float(z[3]))
        self.assertGreater(logits[0], logits[1])

    def test_held_right_edge_vs_fresh_label(self):
        # An example of a held first R and trained second R, with no intervening R updates.
        # After moving R,L without eating, two costs of .5625 have accrued.
        zero = jnp.zeros((3, 3))
        initial = observer.initial()
        def obs(b):
            return observer.observation(zero, zero, b, 2.0)

        u0, before = observer.predict(initial, obs(6.0), 1)
        u2, pred = observer.predict(initial, obs(4.875), 1)
        k = 0.4 * float(u0 @ u2)
        actual = fresh = 0.0
        for y, prob in [(1.0, 0.2), (0.0, 0.8)]:
            # Audit one strip coordinate. Other columns update independently.
            target = pred.at[5].set(y)
            learned = observer.update(initial, 1, u2, pred, target, True)
            _, after = observer.predict(learned, obs(6.0), 1)
            p, q = float(before[5]), float(after[5])
            self.assertAlmostEqual(q - p, k * (y - 0.2), places=6)
            actual += prob * ((p - y) ** 2 - (q - y) ** 2)
            fresh += prob * sum(r * ((p - z) ** 2 - (q - z) ** 2) for z, r in [(1.0, 0.2), (0.0, 0.8)])
            np.testing.assert_array_equal(learned[3], initial[3])
        self.assertAlmostEqual(actual, 0.16 * (2 * k - k * k), places=6)
        self.assertAlmostEqual(fresh, -0.16 * k * k, places=6)
        self.assertGreater(actual, 0.0)
        self.assertLess(fresh, 0.0)

    def test_checkpoint_from_scratch(self):
        # Adapted from Gemini Neon's independent NumPy calculation. No snapshots.
        tr, aux, pr = (audit.load(k) for k in ("traces", "audit", "probes"))
        predictions = np.empty_like(pr["observer"], dtype=float)
        gains = np.zeros((256, 14))
        def score(held, bias, features, w, actions, y):
            if not held:
                return 0.0
            pred = bias + np.einsum("ki,kij->kj", features[held], w[actions[held]])
            return ((pred - y[held]) ** 2).mean()

        for i in range(256):
            w = np.zeros((5, 21, 20))
            held = []
            obs = tr["obs"][i, :14].astype(float)
            features = np.column_stack([np.ones(14), obs])
            features /= np.linalg.norm(features, axis=-1, keepdims=True)
            y = tr["target"][i, :14].astype(float)
            actions = tr["action"][i, :14]
            self.assertTrue((actions >= 0).all())
            bias = np.array([0.2] * 9 + [0.0] * 11)

            for t, a in enumerate(actions):
                if tr["split"][i, t]:
                    held.append(t)
                    continue
                old = score(held, bias, features, w, actions, y)
                u = features[t]
                w[a] += 0.4 * np.outer(u, y[t] - (bias + u @ w[a]))
                gains[i, t] = old - score(held, bias, features, w, actions, y)
            for j, act in enumerate(pr["actions"][i]):
                v = np.r_[1.0, pr["x"][i, j].astype(float)]
                predictions[i, j] = 0.2 + (v / np.linalg.norm(v)) @ w[act, :, 4]
        np.testing.assert_allclose(predictions, pr["observer"], rtol=0, atol=5e-5)
        np.testing.assert_allclose(gains, aux["progress"][:, :14], rtol=0, atol=5e-5)
        rr, rl, lr, ll = predictions.T
        both = (rr > rl) & (ll > lr)
        self.assertEqual(int(both.sum()), 33)
        self.assertEqual(int((both & (rr > lr) & (ll > rl)).sum()), 17)
