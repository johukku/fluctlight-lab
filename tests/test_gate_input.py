"""Experiment 15A. Optional gate input features, updates and independent checker."""
import os
import unittest

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import jax.numpy as jnp
import numpy as np

from fluctlight.cue_reference import check_batch
from fluctlight.cue_stats import inputs
from fluctlight.models.paid_cue import GATES, MODES, choose, gate_features, rollout

jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)


def simulate(data, mode="learn", gate="off", world="signal"):
    args = data["target"], data[world], data["noise"]
    res = jax.device_get(jax.vmap(lambda a, b, c: rollout(a, b, c, mode, gate=gate))(*args))
    check_batch(*args, mode, res, gate=gate)
    return res


def two_room_batch():
    return dict(
        target=np.array([[1, 1]], dtype=np.int32),
        signal=np.array([[1, 1]], dtype=np.int32),
        noise=np.array([[[40., 40.], [-40., 40.]]], dtype=np.float32),
    )


class GateInput(unittest.TestCase):
    def test_default_off_and_same_initial_probability(self):
        data = inputs("pilot", 2)
        args = data["target"], data["signal"], data["noise"]
        for mode in MODES:
            default = jax.device_get(jax.vmap(lambda a, b, c: rollout(a, b, c, mode))(*args))
            check_batch(*args, mode, default)
            off = simulate(data, mode, gate="off")
            for key in default:
                np.testing.assert_array_equal(default[key], off[key])
            expected_p0 = 0.0 if mode == "direct" else 0.5
            for gate in GATES:
                res = simulate(data, mode, gate=gate)
                dim = 3 if gate == "off" else 4
                self.assertEqual(res["weights"].shape, (2, 32, dim))
                self.assertEqual(res["trace"].shape, (2, 32, dim))
                np.testing.assert_array_equal(res["p_look"][:, 0], expected_p0)
                if mode == "fixed":
                    np.testing.assert_array_equal(res["weights"], 0.0)
                if mode == "direct" and gate != "off":
                    np.testing.assert_array_equal(res["weights"][..., 3], 0.0)
                    np.testing.assert_array_equal(res["trace"][..., 3], 0.0)

    def test_fourth_learns_decays_and_diverges_on_body_change(self):
        data = two_room_batch()
        rh = simulate(data, "learn", gate="hunger")
        rc = simulate(data, "learn", gate="constant")
        for res in (rh, rc):
            self.assertNotEqual(float(res["weights"][0, 0, 3]), 0.0)
            self.assertNotEqual(float(res["weights"][0, 1, 3]), 0.0)
            np.testing.assert_allclose(res["trace"][0, 0, 3], 0.128, atol=1e-6)
        self.assertNotEqual(float(rh["p_look"][0, 1]), float(rc["p_look"][0, 1]))

    def test_gate_features_and_body_contrast(self):
        np.testing.assert_array_equal(gate_features(jnp.float32(2.0), "off"), [1., 0., 0.])
        np.testing.assert_allclose(gate_features(jnp.float32(2.0), "hunger"), [1., 0., 0., 0.8], atol=1e-6)
        np.testing.assert_allclose(gate_features(jnp.float32(8.0), "hunger"), [1., 0., 0., 0.2], atol=1e-6)
        np.testing.assert_array_equal(gate_features(jnp.float32(12.0), "hunger"), [1., 0., 0., 0.0])
        np.testing.assert_array_equal(gate_features(jnp.float32(2.0), "constant"), np.array([1., 0., 0., 0.4], np.float32))
        np.testing.assert_array_equal(gate_features(jnp.float32(8.0), "constant"), np.array([1., 0., 0., 0.4], np.float32))

        w = jnp.array([0.0, 0.0, 0.0, 2.0], dtype=jnp.float32)
        zero = jnp.float32(0.0)
        _, p_low, _ = choose(w, gate_features(jnp.float32(2.0), "hunger"), zero)
        _, p_high, _ = choose(w, gate_features(jnp.float32(8.0), "hunger"), zero)
        self.assertGreater(float(p_low), float(p_high))
        np.testing.assert_allclose([float(p_low), float(p_high)], [1 / (1 + np.exp(-1.6)), 1 / (1 + np.exp(-0.4))], atol=1e-6)

        _, c_low, _ = choose(w, gate_features(jnp.float32(2.0), "constant"), zero)
        _, c_high, _ = choose(w, gate_features(jnp.float32(8.0), "constant"), zero)
        self.assertEqual(float(c_low), float(c_high))
        np.testing.assert_allclose(float(c_low), 1 / (1 + np.exp(-0.8)), atol=1e-6)

        with self.assertRaises(ValueError):
            gate_features(jnp.array([2.0, 8.0], dtype=jnp.float32), "hunger")

    def test_checker_corruptions_and_invalid_gate(self):
        data = two_room_batch()
        args = data["target"], data["signal"], data["noise"]
        ro = simulate(data, "learn", gate="off")
        rh = simulate(data, "learn", gate="hunger")
        rc = simulate(data, "learn", gate="constant")

        with self.assertRaises(AssertionError):
            check_batch(*args, "learn", rh, gate="constant")
        with self.assertRaises(AssertionError):
            check_batch(*args, "learn", rc, gate="hunger")
        with self.assertRaises(ValueError):
            check_batch(*args, "learn", ro, gate="hunger")
        with self.assertRaises(ValueError):
            check_batch(*args, "learn", rh, gate="off")

        for gate, res in (("hunger", rh), ("constant", rc)):
            for key in ("weights", "trace"):
                bad = dict(res)
                bad[key] = res[key].copy()
                bad[key][0, 1, 3] += np.float32(1e-4)
                with self.assertRaises(AssertionError):
                    check_batch(*args, "learn", bad, gate=gate)
                check_batch(*args, "learn", bad, gate=gate, tol=1e-3)

        rd = simulate(data, "direct", gate="hunger")
        for key in ("weights", "trace"):
            bad = dict(rd)
            bad[key] = rd[key].copy()
            bad[key][0, 1, 3] = np.float32(1e-6)
            with self.assertRaises(AssertionError):
                check_batch(*args, "direct", bad, gate="hunger")

        for bad_gate in ("bad", "", None, 1):
            with self.assertRaises(ValueError):
                gate_features(jnp.float32(6.0), bad_gate)
            with self.assertRaises(ValueError):
                rollout(args[0][0], args[1][0], args[2][0], "learn", gate=bad_gate)
            with self.assertRaises(ValueError):
                check_batch(*args, "learn", ro, gate=bad_gate)
        with self.assertRaises(TypeError):
            rollout(args[0][0], args[1][0], args[2][0], "learn", "off")
        with self.assertRaises(TypeError):
            check_batch(*args, "learn", ro, 5e-5, "off")
