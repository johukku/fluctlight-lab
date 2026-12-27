"""Exp 27 hand-built edge cases, independent of all study seeds."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from fluctlight import return_stats as st
from fluctlight.models import forager, observer, return_score

jax.config.update("jax_default_matmul_precision", "highest")


class ScoreTests(unittest.TestCase):
    def test_denominator_and_storage(self):
        # One food error of 1 removed on action 0. A held action 1 stays in the denominator.
        mem = return_score.empty(4)
        before = observer.initial()
        x = jnp.zeros(20)
        _, p = observer.predict(before, x, 0)
        y = p.at[0].add(1.0)
        after = before.at[0, 0, 0].set(1.0)
        mask = jnp.array([1.0, 1.0])

        def step(bank, model, act, held, target=y):
            return return_score.score(
                bank, before, model, x, jnp.int32(act), target, p, jnp.bool_(True), jnp.bool_(held), mask
            )

        _, empty = step(mem, after, 0, False)
        self.assertTrue(bool(empty["empty_eval"]))
        self.assertEqual(float(empty["progress"]), 0.0)
        mem, first = step(mem, before, 0, True)
        self.assertEqual(float(first["exchange"]), 0.0)
        _, one = step(mem, after, 0, False)
        self.assertAlmostEqual(float(one["progress"]), 1 / 20)
        mem, second = step(mem, before, 1, True, p)
        self.assertAlmostEqual(float(second["exchange"]), 1 / 40)
        self.assertEqual(float(second["delivered"]), 0.0)
        _, none = step(mem, before, 0, False)
        self.assertEqual(float(none["progress"]), 0.0)
        _, two = step(mem, after, 0, False)
        self.assertAlmostEqual(float(two["food_gain"]), 1 / 40)
        self.assertEqual(float(two["body_gain"]), 0.0)
        _, worse = return_score.score(
            mem, after, before, x, jnp.int32(0), y, y, jnp.bool_(True), jnp.bool_(False), mask
        )
        self.assertAlmostEqual(float(worse["progress"]), -1 / 40)

    def test_storage_and_fixed_path(self):
        # god_experiment: true. Changes in the modulator cannot change this prescribed path.
        food = np.zeros((16, 16), np.float32)
        noise = np.zeros((4, 5), np.float32)
        noise[np.arange(4), [1, 3, 1, 3]] = 100.0
        split = np.array([True, False, False, False])
        r = jax.device_get(forager.return_arms(food, noise, split))
        st.check_tape(r, split)
        old = jax.device_get(forager.rollout(food, noise, "learn", observer_holdout=split))
        for key in old:
            np.testing.assert_array_equal(r[key][0], old[key], err_msg=key)
        for key in ("action", "model", "progress", "components"):
            for j in range(1, 4):
                np.testing.assert_array_equal(r[key][0], r[key][j], err_msg=key)
        np.testing.assert_array_equal(r["model"][:, 0], 0.0)
        np.testing.assert_array_equal(r["delivered"][0], 0.0)
        np.testing.assert_array_equal(r["progress"][:, :2], 0.0)
        self.assertGreater(float(r["progress"][1, 2]), 0.0)
        np.testing.assert_allclose(
            r["delivered"][1], r["delivered"][2] + r["delivered"][3], rtol=0, atol=st.TOLERANCE
        )

    def test_forget_reacquire_and_independent_labels(self):
        # god_experiment: true, scripted right head. Only one output varies.
        x = jnp.zeros(20)
        act = jnp.int32(1)
        w = observer.initial()
        mem = return_score.empty(4)
        u, prior = observer.predict(w, x, act)

        def point(before, after, target, held):
            _, p = observer.predict(before, x, act)
            return return_score.score(
                mem,
                before,
                after,
                x,
                act,
                target,
                p,
                jnp.bool_(True),
                jnp.bool_(held),
                jnp.array([1.0, 1.0]),
            )

        correct = prior.at[5].set(1.0)
        mem, _ = point(w, w, correct, True)
        scores = []
        for label in (1.0, 0.0, 1.0):
            target = prior.at[5].set(label)
            _, p = observer.predict(w, x, act)
            new = observer.update(w, act, u, p, target, jnp.bool_(True))
            mem, result = point(w, new, target, False)
            scores.append(float(result["progress"]))
            w = new
        self.assertGreater(scores[0], 0)
        self.assertLess(scores[1], 0)
        self.assertGreater(scores[2], 0)

        # Exact independent Bernoulli(.2) table for held and training labels.
        expectation = 0.0
        for a, pa in ((0.0, 0.8), (1.0, 0.2)):
            for b, pb in ((0.0, 0.8), (1.0, 0.2)):
                w = observer.initial()
                mem = return_score.empty(2)
                mem, _ = point(w, w, prior.at[5].set(a), True)
                target = prior.at[5].set(b)
                new = observer.update(w, act, u, prior, target, jnp.bool_(True))
                _, result = point(w, new, target, False)
                expectation += pa * pb * float(result["progress"])
        self.assertAlmostEqual(expectation, -0.16 * 0.4**2 / 20, places=7)

    def test_death_is_the_last_observation(self):
        # No food, one evaluation per block. Step 15 is fatal and is a held action.
        noise = np.zeros((16, 5), np.float32)
        noise[:, 4] = 100.0
        split = np.arange(16) % 4 == 2
        r = jax.device_get(forager.return_arms(np.zeros((16, 16)), noise, split))
        st.check_tape(r, split)
        np.testing.assert_array_equal(r["alive"][:, 13], True)
        np.testing.assert_array_equal(r["alive"][:, 14:], False)
        np.testing.assert_array_equal(r["action"][:, 14], 4)
        np.testing.assert_array_equal(r["stored"][:, 14], True)
        np.testing.assert_array_equal(r["action"][:, 15], -1)
        np.testing.assert_array_equal(r["trained"][:, 15], False)
        np.testing.assert_array_equal(r["model"][:, 14], r["model"][:, 15])


class CountingTests(unittest.TestCase):
    def test_crossings(self):
        def counts(positions):
            return st.crossings(np.full(len(positions), 8), positions, np.ones(len(positions)))

        self.assertEqual(counts([8, 8, 8]), (0, 0))
        self.assertEqual(counts([9, 8, 9, 8]), (2, 2))
        self.assertEqual(counts([9, 8, 8]), (1, 0))
        self.assertEqual(counts([8] * 11 + [9, 8, 9]), (1, 1))
        self.assertEqual(st.crossings([8] * 3, [9, 8, 8], [1, 3, -1]), (0, 0))
        with self.assertRaises(ValueError):
            st.crossings([8] * 4, [9, 9, 8, 9], [1, -1, 3, 1])

    def test_primary_stops_at_14(self):
        shape = (1, 4, 15)
        history = {
            "action": np.full(shape, 4),
            "alive": np.ones(shape, bool),
            "x": np.full(shape, 8),
            "y": np.full(shape, 8),
        }
        history["x"][0, 1, 11:] = [9, 8, 9, 8]
        history["action"][0, 1, 11:] = [1, 3, 1, 3]
        rows = st.primary_rows(history)
        np.testing.assert_array_equal(rows["counts"], [[0, 1, 0, 0]])
        np.testing.assert_array_equal(rows["difference"], [1])
        history["alive"][0, 2, 13] = False
        with self.assertRaises(ValueError):
            st.primary_rows(history)

    def test_conservative_interval(self):
        for a, b, expected in [
            ((-0.01, 0.01), (-0.01, 0.01), "within"),
            ((-0.01, 0.01), (-0.01, 0.02), "hold"),
            ((0.03, 0.05), (0.02, 0.06), "hold"),
            ((0.03, 0.05), (0.025, 0.06), "increase"),
            ((-0.05, -0.03), (-0.06, -0.025), "decrease"),
        ]:
            self.assertEqual(st.decision(a, b, informative=True), expected)
            self.assertEqual(st.decision(a, b, informative=False), "hold")
