import unittest

import jax
import jax.numpy as jnp
import numpy as np

from fluctlight.models import forager as f, observer
from fluctlight.observer_audit import audit_world, controls

jax.config.update("jax_default_matmul_precision", "highest")


class TestObserver(unittest.TestCase):
    def test_one_step_sgd(self):
        obs = jnp.arange(20, dtype=jnp.float32) / 20
        target = 1 - obs
        w = observer.initial()
        u, pred = observer.predict(w, obs, 1)
        grad = jax.grad(lambda a: jnp.mean((target - observer.predict(a, obs, 1)[1])**2))(w)
        after = observer.update(w, 1, u, pred, target, True)
        np.testing.assert_allclose(after, w - 4*grad, atol=1e-6)
        np.testing.assert_array_equal(after[3], 0)
        np.testing.assert_array_equal(observer.update(w, 1, u, pred, target, False), w)

    def test_repeated_cell_and_passivity(self):
        food = jnp.zeros((16, 16)).at[8, 10].set(3.)
        noise = jnp.eye(5)[jnp.array([1, 3, 1, 3] * 5)] * 20
        held = jnp.arange(20) % 4 == 0
        a = jax.device_get(f.rollout(food, noise, "learn", log_grid=True))
        b = jax.device_get(f.rollout(food, noise, "learn", log_grid=True, observer_holdout=held))
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        audit, err, residual = audit_world(0, np.asarray(food), b, np.asarray(held))
        self.assertLess(err, 5e-5)
        self.assertLess(residual, 5e-5)
        self.assertGreater(audit["duplicate_n"][2], 0)
        np.testing.assert_array_equal(b["model"][0], 0)
        np.testing.assert_array_equal(b["model"][4], b["model"][3])
        np.testing.assert_array_equal(b["model"][-1], b["model"][14])
        self.assertTrue(np.all(audit["progress"][held] == 0))

    def test_no_training_or_future_target(self):
        x = jnp.zeros((16, 16))
        noise = jnp.eye(5)[jnp.array([1, 1, 1])] * 10
        split = jnp.array([False, True, True])
        a, b = [f.rollout(g, noise, "learn", observer_holdout=split) for g in [x, x.at[8, 10].set(3)]]
        np.testing.assert_array_equal(a["prediction"][0], b["prediction"][0])
        self.assertNotEqual(a["target"][0, 5], b["target"][0, 5])
        self.assertFalse(np.array_equal(a["model"][0], b["model"][0]))
        obs = np.zeros((1, 4, 20))
        obs[0, :2, 5], obs[0, 2:, 3] = 1, 1
        act = np.array([[1, 3, 1, 3]])
        y = np.zeros_like(obs)
        y[0, [0, 3], 4] = 1
        pred = controls(obs, act, y, np.ones((1, 4), bool), obs, act)
        for values in pred.values():
            self.assertGreaterEqual(np.mean((values - y[:, :, 4])**2), .25-1e-12)
