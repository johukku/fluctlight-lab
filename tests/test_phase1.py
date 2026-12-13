"""Unit tests for Phase 1 single-individual movement, observation, intake, and metabolism."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from fluctlight.dynamics import phase1 as p


class PhaseOneTests(unittest.TestCase):
    def test_move_observe_eat_conserves_energy_and_id(self):
        food = jnp.array([[1.0, 3.0], [0.0, 0.0]], dtype=jnp.float32)
        w0 = p.initial(food, jnp.array([0, 0], dtype=jnp.int32))
        self.assertEqual(w0.pos.shape, (1, 2))
        self.assertEqual(w0.pos.dtype, jnp.int32)
        self.assertEqual(w0.uid.dtype, jnp.int32)
        self.assertEqual(w0.alive.dtype, jnp.bool_)
        self.assertEqual(w0.body.dtype, jnp.float32)
        self.assertEqual(w0.reserve.dtype, jnp.float32)
        self.assertEqual(w0.food.dtype, jnp.float32)

        w1, eaten1 = p.act(w0, p.RIGHT)
        self.assertEqual(float(eaten1), 0.0)
        np.testing.assert_array_equal(w1.pos, [[0, 1]])
        np.testing.assert_array_equal(w1.uid, [1])

        food3x3, wall3x3 = p.observe(w1)
        self.assertEqual(food3x3.shape, (3, 3))
        self.assertEqual(wall3x3.shape, (3, 3))
        self.assertEqual(wall3x3.dtype, jnp.bool_)
        self.assertEqual(float(food3x3[1, 1]), 3.0)
        self.assertEqual(float(food3x3[1, 0]), 1.0)
        np.testing.assert_array_equal(
            food3x3,
            [[0.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 0.0]],
        )
        np.testing.assert_array_equal(
            wall3x3,
            [[True, True, True], [False, False, True], [False, False, True]],
        )

        w2, eaten2 = p.act(w1, p.EAT)
        self.assertEqual(float(eaten2), 3.0)
        np.testing.assert_array_equal(w2.body, [9.0])
        np.testing.assert_array_equal(w2.reserve, [2.0])
        np.testing.assert_array_equal(w2.food, [[1.0, 0.0], [0.0, 0.0]])
        total = float(w2.body[0] + w2.reserve[0] + jnp.sum(w2.food))
        self.assertEqual(total, 12.0)
        np.testing.assert_array_equal(w2.uid, [1])

    def test_walls_block_movement(self):
        food = jnp.zeros((2, 2), dtype=jnp.float32)
        tl = p.initial(food, jnp.array([0, 0], dtype=jnp.int32))
        for action in (p.UP, p.LEFT):
            with self.subTest(corner="top_left", action=action):
                nxt, eaten = p.act(tl, action)
                np.testing.assert_array_equal(nxt.pos, [[0, 0]])
                self.assertEqual(float(eaten), 0.0)

        br = p.initial(food, jnp.array([1, 1], dtype=jnp.int32))
        for action in (p.DOWN, p.RIGHT):
            with self.subTest(corner="bottom_right", action=action):
                nxt, eaten = p.act(br, action)
                np.testing.assert_array_equal(nxt.pos, [[1, 1]])
                self.assertEqual(float(eaten), 0.0)

    def test_body_capacity_spills_surplus_to_reserve(self):
        food = jnp.array([[7.0]], dtype=jnp.float32)
        w = p.initial(food, jnp.array([0, 0], dtype=jnp.int32))
        nxt, eaten = p.act(w, p.EAT)
        self.assertEqual(float(eaten), 7.0)
        np.testing.assert_array_equal(nxt.body, [10.0])
        np.testing.assert_array_equal(nxt.reserve, [5.0])
        np.testing.assert_array_equal(nxt.food, [[0.0]])

    def test_observe_hides_out_of_view_food(self):
        food = jnp.zeros((5, 5), dtype=jnp.float32)
        w = p.initial(food, jnp.array([1, 1], dtype=jnp.int32))
        obs = p.observe(w)
        self.assertEqual(len(obs), 2)
        hidden = w._replace(food=w.food.at[4, 4].set(9.0).at[0, 4].set(5.0))
        obs_hidden = p.observe(hidden)
        np.testing.assert_array_equal(obs_hidden[0], obs[0])
        np.testing.assert_array_equal(obs_hidden[1], obs[1])
        self.assertFalse(bool(jnp.any(obs[1])))

        visible = hidden._replace(food=hidden.food.at[2, 2].set(4.0))
        vis_food, _ = p.observe(visible)
        self.assertEqual(float(vis_food[2, 2]), 4.0)

    def test_step_metabolism_refill_death_and_frozen_after_death(self):
        food = jnp.array([[5.0, 0.0]], dtype=jnp.float32)
        base = p.initial(food, jnp.array([0, 0], dtype=jnp.int32))

        for b, s, exp_b, exp_s, exp_spent, exp_alive in [
            (0.125, 2.0, 1.0, 0.625, 0.5, True),
            (0.125, 0.375, 0.0, 0.0, 0.5, False),
            (0.25, 0.1, 0.0, 0.0, 0.35, False),
        ]:
            with self.subTest(body=b, reserve=s):
                w = base._replace(
                    body=jnp.array([b], dtype=jnp.float32),
                    reserve=jnp.array([s], dtype=jnp.float32),
                )
                nxt, eaten, spent = p.step(w, p.UP)
                self.assertEqual(float(eaten), 0.0)
                np.testing.assert_allclose(
                    [nxt.body[0], nxt.reserve[0], spent],
                    [exp_b, exp_s, exp_spent],
                    rtol=1e-6,
                    atol=0.0,
                )
                self.assertEqual(bool(nxt.alive[0]), exp_alive)

                if not exp_alive:
                    for action in (p.RIGHT, p.EAT):
                        after, eaten2, spent2 = p.step(nxt, action)
                        self.assertEqual(float(eaten2), 0.0)
                        self.assertEqual(float(spent2), 0.0)
                        for field in nxt._fields:
                            np.testing.assert_array_equal(
                                getattr(after, field), getattr(nxt, field)
                            )

    def test_jit_and_scan_compatibility(self):
        food = jnp.array([[1.0, 3.0], [0.0, 0.0]], dtype=jnp.float32)
        w0 = p.initial(food, jnp.array([0, 0], dtype=jnp.int32))
        actions = jnp.array([p.RIGHT, p.EAT, p.DOWN, p.LEFT], dtype=jnp.int32)

        def body_fn(state, action):
            nxt, eaten, spent = p.step(state, action)
            return nxt, (eaten, spent)

        final_w, (eaten_seq, spent_seq) = jax.jit(
            lambda w, acts: jax.lax.scan(body_fn, w, acts)
        )(w0, actions)

        np.testing.assert_array_equal(final_w.pos, [[1, 0]])
        np.testing.assert_array_equal(final_w.uid, [1])
        np.testing.assert_array_equal(eaten_seq, [0.0, 3.0, 0.0, 0.0])
        np.testing.assert_array_equal(spent_seq, [0.5, 0.5, 0.5, 0.5])
        np.testing.assert_allclose(final_w.body, [7.0], rtol=1e-6, atol=0.0)
        np.testing.assert_allclose(final_w.reserve, [2.0], rtol=1e-6, atol=0.0)

        obs_jit = jax.jit(p.observe)(final_w)
        self.assertEqual(obs_jit[0].shape, (3, 3))
        self.assertEqual(obs_jit[1].shape, (3, 3))


if __name__ == "__main__":
    unittest.main()
