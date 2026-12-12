"""Independent checks for the Phase 0 fixture, with fixed physical inputs."""

import unittest

import jax.numpy as jnp
import numpy as np

from fluctlight.dynamics import phase0 as p


class PhaseZeroTests(unittest.TestCase):
    def test_intake_and_drive_have_distinct_controls(self):
        w = p.initial(9)._replace(food=jnp.array([[5., 7.], [3., 1.]]))
        # Every site requests food. Only the occupied one can consume it.
        new, eaten = p.feed(w, jnp.ones(4, dtype=bool))
        np.testing.assert_array_equal(eaten, [5, 0, 0, 0])
        np.testing.assert_array_equal(new.food, [[0, 7], [3, 1]])
        np.testing.assert_array_equal(new.body, [10, 0, 0, 0])
        np.testing.assert_array_equal(new.reserve, [3, 0, 0, 0])
        goals = jnp.array([5., 10.])
        np.testing.assert_allclose(p.drive(w.body[0], goals), [0, .16], atol=1e-7)
        np.testing.assert_array_equal(p.drive(new.body[0], goals), [0, 0])
        # Positive control: changing real capacity must change the split.
        lower, _ = p.feed(w, w.alive, capacity=8.)
        self.assertEqual((float(lower.body[0]), float(lower.reserve[0])), (8., 5.))
        skipped, _ = p.feed(w, ~w.alive)
        np.testing.assert_array_equal(skipped.food, w.food)
        np.testing.assert_array_equal(skipped.body, w.body)
        np.testing.assert_array_equal(skipped.reserve, w.reserve)

    def test_fractional_reserves_and_exhaustion(self):
        # Body first, then reserve. Refill only to 1 after paying the cost of 0.5.
        for b, s, expected_b, expected_s, transfer, spent in [
            (0.125, 2., 1., 0.625, 1.375, .5),
            (0.125, 0.5, .125, 0., .5, .5),
            (0.125, 0.375, 0., 0., .375, .5),
            (0.125, 0.25, 0., 0., .25, .375),
            # An FP32 subtraction followed by an addition can leave a ghost.
            (0.25, 0.1, 0., 0., .1, .35),
            (0.2, 0.1, 0., 0., .1, .3),
            (2.75, 0.1, 2.25, .1, 0., .5),
        ]:
            with self.subTest(body=b, reserve=s):
                w = p.initial(7)
                w = w._replace(body=w.body.at[0].set(b), reserve=w.reserve.at[0].set(s))
                new, moved, cost, died = p.metabolize(w)
                np.testing.assert_allclose(
                    [new.body[0], new.reserve[0], moved[0], cost[0]],
                    [expected_b, expected_s, transfer, spent], rtol=1e-6, atol=0,
                )
                self.assertEqual(bool(died[0]), expected_b == 0.)
                self.assertEqual(bool(new.alive[0]), expected_b > 0.)
                self.assertTrue(np.all(np.asarray(new.reserve) >= 0))
                self.assertTrue(np.all(np.asarray(new.body) >= 0))
                if expected_b == 0.:
                    _, moved2, cost2, died2 = p.metabolize(new)
                    self.assertFalse(any(np.asarray(a).any() for a in (moved2, cost2, died2)))

    @staticmethod
    def occupied():
        return p.initial(17)._replace(
            clock=jnp.int32(25), next_id=jnp.int32(97),
            alive=jnp.ones(4, dtype=bool), uid=jnp.array([40, 18, 83, 14]),
            body=jnp.array([6., 5., .25, 6.]), reserve=jnp.array([4., 1., 0., 7.]),
            marker=jnp.array([6, 5, 4, 3]), memory=jnp.array([1., 2., 3., 4.]),
            eligibility=jnp.array([.125, .25, .75, .5]),
            individual_keys=jnp.arange(8, dtype=jnp.uint32).reshape(4, 2),
            peer_id=jnp.array([83, 40, 18, 83]),
        )

    def test_local_observation_filters_hidden_information(self):
        w = self.occupied()
        hidden = w._replace(
            marker=w.marker + 10, body=w.body.at[1].set(9.),
            food=w.food.at[1, 1].set(8.), reserve=w.reserve.at[3].set(1.),
        )
        obs = p.observe(w, 0)
        self.assertEqual(obs._fields, ("body", "reserve", "local_food"))
        np.testing.assert_array_equal(obs, (6., 4., 0.))
        np.testing.assert_array_equal(p.observe(hidden, 0), obs)
        visible = hidden._replace(food=hidden.food.at[0, 0].set(2.))
        np.testing.assert_array_equal(p.observe(visible, 0), (6., 4., 2.))

    def test_contested_birth_reuses_a_slot_but_not_an_identity(self):
        w = self.occupied()
        opened, _, _, deaths = p.metabolize(w)
        np.testing.assert_array_equal(deaths, [False, False, True, False])
        np.testing.assert_array_equal(opened.peer_id, [0, 40, 0, 0])
        new, event = p.settle_birth(opened, jnp.ones(4, dtype=bool))
        self.assertCountEqual(np.asarray(event.reason).tolist(),
                              [p.BORN, p.LOST_DRAW, p.INSUFFICIENT, p.DEAD])
        self.assertEqual(int(event.reason[1]), p.INSUFFICIENT)
        self.assertEqual(int(event.reason[2]), p.DEAD)
        winner = int(np.flatnonzero(np.asarray(event.reason) == p.BORN)[0])
        self.assertIn(winner, (0, 3))
        np.testing.assert_array_equal(new.uid, [40, 18, 97, 14])
        self.assertEqual(int(new.parent[2]), int(opened.uid[winner]))
        self.assertEqual(int(new.born[2]), 25)
        self.assertEqual(int(new.next_id), 98)
        self.assertTrue(bool(new.alive.all()))
        np.testing.assert_array_equal(new.body, [5.5, 4.5, 3., 5.5])
        np.testing.assert_array_equal(new.peer_id, [0, 40, 0, 0])
        np.testing.assert_array_equal(new.eligibility, [.125, .25, 0., .5])
        np.testing.assert_array_equal(new.memory, [1., 2., 0., 4.])
        np.testing.assert_array_equal(new.marker, [6, 5, 0, 3])
        self.assertFalse(np.array_equal(new.individual_keys[2], w.individual_keys[2]))
        self.assertTrue(np.asarray(new.individual_keys[2]).any())
        expected_paid = np.zeros(4)
        expected_paid[winner] = 4.
        np.testing.assert_array_equal(event.paid, expected_paid)
        np.testing.assert_array_equal(event.loss, expected_paid / 4.)
        np.testing.assert_array_equal(new.reserve, np.asarray(opened.reserve) - expected_paid)

    def test_failed_birth_does_not_bill_or_allocate(self):
        full = self.occupied()
        opened, *_ = p.metabolize(full)
        for w, requests, reasons in [
            (full, [True, False, False, True], [p.FULL, p.NO_REQUEST, p.NO_REQUEST, p.FULL]),
            (opened, [False, True, True, False], [p.NO_REQUEST, p.INSUFFICIENT, p.DEAD, p.NO_REQUEST]),
        ]:
            with self.subTest(reasons=reasons):
                new, event = p.settle_birth(w, jnp.array(requests))
                np.testing.assert_array_equal(event.reason, reasons)
                np.testing.assert_array_equal(event.paid, np.zeros(4))
                np.testing.assert_array_equal(event.loss, np.zeros(4))
                for field in w._fields:
                    if field != "key":
                        np.testing.assert_array_equal(getattr(w, field), getattr(new, field))
