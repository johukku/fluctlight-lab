"""Experiment 18 scoring protocol regression tests for zones.rollout and check_adaptation."""
import os
import unittest

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import numpy as np

from fluctlight.adaptation_reference import check_adaptation
from fluctlight.models import zones

jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)

BASE = np.float32(1.125)
_JIT = {}

_COMMON_KEYS = (
    "gate", "side", "seen", "alive", "body", "reserve", "eaten", "spent", "food_total",
    "baseline", "weights", "trace", "visits", "theta", "held", "progress", "error",
    "loss", "change", "probs", "clips", "finite",
)


def run18(roles, marks, outcomes, noise, meals, protocol):
    fn = _JIT.get(protocol)
    if fn is None:
        fn = jax.jit(
            lambda r, m, o, z, f: zones.rollout(
                r, m, o, z, "equal", "progress",
                schedule="recent", meals=f, protocol=protocol,
            )
        )
        _JIT[protocol] = fn
    return jax.device_get(fn(roles, marks, outcomes, noise, meals))


def forced_noise(gates, side_noise=-70.0):
    n = len(gates)
    noise = np.zeros((n, 4), dtype=np.float32)
    noise[np.arange(n), gates] = 70.0
    noise[:, 3] = side_noise
    return noise


def check_conservation_and_loss(test, res, meals):
    test.assertTrue(res["finite"].all())
    test.assertTrue(res["alive"].all())
    test.assertEqual(int(res["clips"].sum()), 0)
    init_food = np.float32(2.0 * np.sum(meals, dtype=np.float64))
    eaten_cum = np.cumsum(res["eaten"], dtype=np.float32)
    spent_cum = np.cumsum(res["spent"], dtype=np.float32)
    np.testing.assert_array_equal(res["food_total"] + eaten_cum, np.full_like(eaten_cum, init_food))
    np.testing.assert_array_equal(
        res["body"] + res["reserve"] + spent_cum, np.float32(8.0) + eaten_cum
    )
    np.testing.assert_allclose(
        np.diff(res["loss"], prepend=np.float32(0.0)),
        res["change"] - res["progress"],
        atol=1e-6,
    )


def stack_results(results):
    keys = results[0].keys()
    return {k: np.stack([r[k] for r in results], axis=0) for k in keys}


class ScoringTests(unittest.TestCase):
    def test_p_q_r_permuted_gate_interleaved_scoring_and_divergence(self):
        n = 256
        roles = np.array([2, 0, 1], dtype=np.int32)  # N=0, K=1, U=2
        k_gate = 1
        marks = np.where((np.arange(n) % 2) == 0, 1, -1).astype(np.int32)
        n_out = np.where((np.arange(n) % 3) == 0, 1, -1).astype(np.int32)
        outcomes = np.stack([n_out, np.zeros(n, dtype=np.int32), marks], axis=1)
        outcomes[128:, k_gate] = -marks[128:]
        meals = np.full((n, 3), BASE, dtype=np.float32)

        # All 3 gates visited pre-half (K has 3 odd visits); post-half interleaves K with N/U.
        gates = np.where((np.arange(n) % 2) == 0, 0, 2).astype(np.int32)
        gates[[1, 41, 125]] = k_gate
        gates[[130, 133, 135, 137, 140, 143]] = k_gate
        noise = forced_noise(gates)

        p = run18(roles, marks, outcomes, noise, meals, "save_on")
        q = run18(roles, marks, outcomes, noise, meals, "old_on")
        r = run18(roles, marks, outcomes, noise, meals, "train_on")

        self.assertEqual(set(p.keys()), set(_COMMON_KEYS))
        self.assertEqual(set(r.keys()), set(_COMMON_KEYS))
        self.assertEqual(set(q.keys()), set(_COMMON_KEYS) | {"scored"})
        self.assertEqual(q["scored"].dtype, np.float32)
        self.assertEqual(q["scored"].shape, (n,))

        for res in (p, q, r):
            check_conservation_and_loss(self, res, meals)
            np.testing.assert_array_equal(res["gate"], gates)
            np.testing.assert_array_equal(res["visits"][127], [64, 3, 61])

        # Pre-switch and non-K post-switch rooms 128-129 match identically across P, Q, R.
        for key in _COMMON_KEYS:
            np.testing.assert_array_equal(p[key][:130], q[key][:130])
            np.testing.assert_array_equal(p[key][:130], r[key][:130])
        np.testing.assert_array_equal(q["scored"][:130], q["progress"][:130])

        # Room 130 (1st post-half K visit): P and Q save; R trains on stale held=0 (-1/48).
        for res in (p, q):
            self.assertEqual(res["held"][130, k_gate], np.float32(-1.0))
            self.assertEqual(res["theta"][130, k_gate], np.float32(0.0))
            self.assertEqual(res["progress"][130], np.float32(0.0))
        self.assertEqual(q["scored"][130], np.float32(0.0))
        self.assertEqual(r["held"][130, k_gate], np.float32(0.0))
        self.assertEqual(r["theta"][130, k_gate], np.float32(-0.25))
        np.testing.assert_allclose(r["progress"][130], np.float32(-1.0 / 48.0), atol=1e-7)
        self.assertFalse(np.array_equal(p["weights"][130], r["weights"][130]))

        # Identical full P/Q actions and predictor state through 2nd post-half K visit (room 133).
        for key in (
            "gate", "side", "seen", "probs", "trace", "visits", "theta", "held",
            "progress", "error", "loss", "change", "body", "reserve", "eaten", "spent", "food_total",
        ):
            np.testing.assert_array_equal(p[key][:134], q[key][:134])
        np.testing.assert_array_equal(p["weights"][:133], q["weights"][:133])
        np.testing.assert_array_equal(p["baseline"][:133], q["baseline"][:133])

        # Room 133 (2nd post-half K visit): same theta & ordinary progress (+7/48), Q scored (-1/48).
        self.assertEqual(p["theta"][133, k_gate], np.float32(-0.25))
        self.assertEqual(q["theta"][133, k_gate], np.float32(-0.25))
        self.assertEqual(q["held"][133, k_gate], np.float32(-1.0))
        np.testing.assert_allclose(p["progress"][133], np.float32(7.0 / 48.0), atol=1e-7)
        np.testing.assert_allclose(q["progress"][133], np.float32(7.0 / 48.0), atol=1e-7)
        np.testing.assert_allclose(q["scored"][133], np.float32(-1.0 / 48.0), atol=1e-7)
        np.testing.assert_allclose(q["scored"][133], r["progress"][130], atol=1e-7)

        # Behavior weights and baseline diverge at room 133; next-room gate probs diverge at 134.
        self.assertFalse(np.array_equal(p["weights"][133], q["weights"][133]))
        self.assertFalse(np.array_equal(p["baseline"][133], q["baseline"][133]))
        np.testing.assert_allclose(
            p["baseline"][133] - q["baseline"][133], np.float32(1.0 / 120.0), atol=1e-6
        )
        self.assertFalse(np.array_equal(p["probs"][134], q["probs"][134]))

        # Later K visits (3rd at 135 save, 4th at 137 train) score on latest held sample.
        self.assertEqual(q["progress"][135], np.float32(0.0))
        self.assertEqual(q["scored"][135], np.float32(0.0))
        self.assertEqual(p["theta"][137, k_gate], np.float32(-0.4375))
        self.assertEqual(q["theta"][137, k_gate], np.float32(-0.4375))
        np.testing.assert_allclose(p["progress"][137], np.float32(21.0 / 256.0), atol=1e-7)
        np.testing.assert_allclose(q["progress"][137], np.float32(21.0 / 256.0), atol=1e-7)
        self.assertEqual(q["scored"][137], q["progress"][137])

        other_rooms = np.arange(n) != 133
        np.testing.assert_array_equal(q["scored"][other_rooms], q["progress"][other_rooms])
        for key in ("theta", "held", "visits", "progress", "error", "loss", "change"):
            np.testing.assert_array_equal(p[key], q[key])

        # Free-choice noise: identical full P/Q actions through 2nd post-half K, weight divergence at t2.
        rng = np.random.default_rng(180)
        free_noise = np.concatenate(
            [rng.gumbel(size=(n, 3)), rng.logistic(size=(n, 1))], axis=1
        ).astype(np.float32)
        p_free = run18(roles, marks, outcomes, free_noise, meals, "save_on")
        q_free = run18(roles, marks, outcomes, free_noise, meals, "old_on")
        check_conservation_and_loss(self, p_free, meals)
        check_conservation_and_loss(self, q_free, meals)
        self.assertGreater(int(q_free["visits"][127, k_gate]), 0)
        post_k = np.flatnonzero(q_free["gate"][128:] == k_gate) + 128
        self.assertGreaterEqual(len(post_k), 2)
        t2 = int(post_k[1])
        for key in ("gate", "side", "seen", "probs", "trace", "visits", "theta", "held", "progress", "loss", "change"):
            np.testing.assert_array_equal(p_free[key][:t2 + 1], q_free[key][:t2 + 1])
        np.testing.assert_array_equal(p_free["weights"][:t2], q_free["weights"][:t2])
        np.testing.assert_array_equal(p_free["baseline"][:t2], q_free["baseline"][:t2])
        self.assertEqual(int(np.sum(q_free["visits"][t2 - 1] > 0)), 3)
        np.testing.assert_allclose(p_free["progress"][t2], np.float32(7.0 / 48.0), atol=1e-7)
        np.testing.assert_allclose(q_free["progress"][t2], np.float32(7.0 / 48.0), atol=1e-7)
        np.testing.assert_allclose(q_free["scored"][t2], np.float32(-1.0 / 48.0), atol=1e-7)
        self.assertFalse(np.array_equal(p_free["weights"][t2], q_free["weights"][t2]))
        self.assertFalse(np.array_equal(p_free["baseline"][t2], q_free["baseline"][t2]))
        other_free = np.arange(n) != t2
        np.testing.assert_array_equal(q_free["scored"][other_free], q_free["progress"][other_free])

    def test_fallback_when_pre_half_k_absent(self):
        n = 256
        roles = np.array([1, 2, 0], dtype=np.int32)  # U=0, N=1, K=2
        k_gate = 2
        marks = np.ones(n, dtype=np.int32)
        outcomes = np.tile(np.array([1, -1, 0], dtype=np.int32), (n, 1))
        outcomes[128:, k_gate] = 1
        gates = np.where((np.arange(n) % 2) == 0, 0, 1).astype(np.int32)
        gates[[129, 132, 134, 136]] = k_gate
        noise = forced_noise(gates)
        meals = np.full((n, 3), BASE, dtype=np.float32)

        save_on = run18(roles, marks, outcomes, noise, meals, "save_on")
        old_on = run18(roles, marks, outcomes, noise, meals, "old_on")
        train_on = run18(roles, marks, outcomes, noise, meals, "train_on")
        save_off = run18(roles, marks, outcomes, noise, meals, "save_off")
        old_off = run18(roles, marks, outcomes, noise, meals, "old_off")

        for res in (save_on, old_on, train_on, save_off, old_off):
            check_conservation_and_loss(self, res, meals)

        self.assertEqual(int(old_on["visits"][127, k_gate]), 0)
        self.assertEqual(old_on["held"][129, k_gate], np.float32(1.0))
        self.assertEqual(old_on["theta"][129, k_gate], np.float32(0.0))
        self.assertEqual(old_on["progress"][129], np.float32(0.0))
        self.assertEqual(old_on["scored"][129], np.float32(0.0))
        self.assertEqual(old_on["theta"][132, k_gate], np.float32(0.25))
        np.testing.assert_allclose(old_on["progress"][132], np.float32(7.0 / 48.0), atol=1e-7)
        np.testing.assert_allclose(old_on["scored"][132], np.float32(7.0 / 48.0), atol=1e-7)

        for key in _COMMON_KEYS:
            np.testing.assert_array_equal(old_on[key], save_on[key])
            np.testing.assert_array_equal(old_on[key], train_on[key])
            np.testing.assert_array_equal(old_off[key], save_off[key])
        np.testing.assert_array_equal(old_on["scored"], old_on["progress"])
        np.testing.assert_array_equal(old_off["scored"], old_off["progress"])

    def test_prior_held_nonzero_synthetic_no_zero_hardcoding(self):
        n = 256
        roles = np.array([2, 1, 0], dtype=np.int32)  # N=0, U=1, K=2
        k_gate = 2
        marks = np.ones(n, dtype=np.int32)
        meals = np.full((n, 3), BASE, dtype=np.float32)

        # Case A: k_start=1, held[127, K]=-1, theta[127, K]=0, post-half xy=+1.
        # True scored = ((-1 - 0)^2 - (-1 - 0.25)^2) / 3 = -9/48 = -3/16 (hardcoding 0 gives -1/48).
        outcomes_a = np.tile(np.array([-1, 1, -1], dtype=np.int32), (n, 1))
        outcomes_a[128:, k_gate] = 1
        gates_a = np.where((np.arange(n) % 2) == 0, 0, 1).astype(np.int32)
        gates_a[120] = k_gate
        gates_a[[129, 131, 133, 135]] = k_gate
        noise_a = forced_noise(gates_a)

        save_a = run18(roles, marks, outcomes_a, noise_a, meals, "save_on")
        old_on_a = run18(roles, marks, outcomes_a, noise_a, meals, "old_on")
        old_off_a = run18(roles, marks, outcomes_a, noise_a, meals, "old_off")

        for res in (save_a, old_on_a, old_off_a):
            check_conservation_and_loss(self, res, meals)

        self.assertEqual(int(old_on_a["visits"][127, k_gate]), 1)
        self.assertEqual(old_on_a["held"][127, k_gate], np.float32(-1.0))
        self.assertEqual(old_on_a["theta"][127, k_gate], np.float32(0.0))
        self.assertEqual(old_on_a["theta"][131, k_gate], np.float32(0.25))
        np.testing.assert_allclose(old_on_a["progress"][131], np.float32(7.0 / 48.0), atol=1e-7)
        np.testing.assert_allclose(old_on_a["scored"][131], np.float32(-3.0 / 16.0), atol=1e-7)
        np.testing.assert_allclose(old_off_a["scored"][131], np.float32(-3.0 / 16.0), atol=1e-7)
        self.assertFalse(np.array_equal(old_on_a["weights"][131], save_a["weights"][131]))
        np.testing.assert_allclose(
            save_a["baseline"][131] - old_on_a["baseline"][131], np.float32(1.0 / 60.0), atol=1e-6
        )
        np.testing.assert_allclose(old_on_a["scored"][135], np.float32(21.0 / 256.0), atol=1e-7)
        self.assertEqual(old_on_a["scored"][135], old_on_a["progress"][135])

        # Case B: k_start=2, held[127, K]=+1, theta[127, K]=+0.25, post-half xy=-1.
        # True scored = ((1 - 0.25)^2 - (1 + 0.0625)^2) / 3 = -145/768 < 0 (hardcoding 0 gives +5/256 > 0).
        outcomes_b = np.tile(np.array([-1, 1, 1], dtype=np.int32), (n, 1))
        outcomes_b[128:, k_gate] = -1
        gates_b = np.where((np.arange(n) % 2) == 0, 0, 1).astype(np.int32)
        gates_b[[118, 120]] = k_gate
        gates_b[[129, 131]] = k_gate
        noise_b = forced_noise(gates_b)

        old_on_b = run18(roles, marks, outcomes_b, noise_b, meals, "old_on")
        check_conservation_and_loss(self, old_on_b, meals)
        self.assertEqual(int(old_on_b["visits"][127, k_gate]), 2)
        self.assertEqual(old_on_b["held"][127, k_gate], np.float32(1.0))
        self.assertEqual(old_on_b["theta"][127, k_gate], np.float32(0.25))
        self.assertEqual(old_on_b["theta"][131, k_gate], np.float32(-0.0625))
        np.testing.assert_allclose(old_on_b["progress"][131], np.float32(175.0 / 768.0), atol=1e-7)
        np.testing.assert_allclose(old_on_b["scored"][131], np.float32(-145.0 / 768.0), atol=1e-7)
        self.assertLess(float(old_on_b["scored"][131]), 0.0)

    def test_on_off_controls_and_unchanged_k(self):
        n = 256
        roles = np.array([2, 0, 1], dtype=np.int32)  # N=0, K=1, U=2
        k_gate = 1
        marks = np.where((np.arange(n) % 2) == 0, 1, -1).astype(np.int32)
        n_out = np.where((np.arange(n) % 3) == 0, 1, -1).astype(np.int32)
        outcomes_same = np.stack([n_out, np.zeros(n, dtype=np.int32), marks], axis=1)
        outcomes_sw = outcomes_same.copy()
        outcomes_sw[128:, k_gate] = marks[128:]
        meals = np.full((n, 3), BASE, dtype=np.float32)

        # Forced-gate trajectory visiting all 3 gates pre-half and only K post-half.
        gates = np.full(n, k_gate, dtype=np.int32)
        gates[[0, 1]] = [0, 2]
        noise = forced_noise(gates)

        protos = ("save_on", "save_off", "old_on", "old_off", "train_on", "train_off")
        sw_runs = {p: run18(roles, marks, outcomes_sw, noise, meals, p) for p in protos}
        for p in ("save_on", "save_off", "train_on", "train_off"):
            self.assertNotIn("scored", sw_runs[p])
        for p in ("old_on", "old_off"):
            self.assertIn("scored", sw_runs[p])
            self.assertEqual(sw_runs[p]["scored"].dtype, np.float32)

        # Shared first half across all 6 protocols.
        for p in protos[1:]:
            for key in _COMMON_KEYS:
                np.testing.assert_array_equal(sw_runs["save_on"][key][:128], sw_runs[p][key][:128])

        # Off controls: identical behavior/physics across save_off, old_off, train_off.
        behavior_keys = (
            "gate", "side", "seen", "weights", "probs", "trace", "baseline",
            "body", "reserve", "eaten", "spent", "food_total",
        )
        for key in behavior_keys:
            np.testing.assert_array_equal(sw_runs["old_off"][key], sw_runs["save_off"][key])
            np.testing.assert_array_equal(sw_runs["old_off"][key], sw_runs["train_off"][key])
        for key in _COMMON_KEYS:
            np.testing.assert_array_equal(sw_runs["old_off"][key], sw_runs["save_off"][key])

        # old_off still records scored (-1/48) at 2nd post-half K visit without altering weights.
        np.testing.assert_array_equal(sw_runs["old_on"]["weights"][:129], sw_runs["old_off"]["weights"][:129])
        self.assertEqual(sw_runs["old_off"]["scored"][128], np.float32(0.0))
        np.testing.assert_allclose(sw_runs["old_off"]["progress"][129], np.float32(7.0 / 48.0), atol=1e-7)
        np.testing.assert_allclose(sw_runs["old_off"]["scored"][129], np.float32(-1.0 / 48.0), atol=1e-7)
        self.assertFalse(np.array_equal(sw_runs["old_on"]["weights"][129], sw_runs["old_off"]["weights"][129]))
        self.assertFalse(np.array_equal(sw_runs["old_on"]["baseline"][129], sw_runs["old_off"]["baseline"][129]))

        # Free-choice off controls and unchanged-K equivalence.
        rng = np.random.default_rng(181)
        free_noise = np.concatenate(
            [rng.gumbel(size=(n, 3)), rng.logistic(size=(n, 1))], axis=1
        ).astype(np.float32)
        free_sw = {p: run18(roles, marks, outcomes_sw, free_noise, meals, p) for p in ("save_off", "old_off", "train_off", "old_on")}
        for key in behavior_keys:
            np.testing.assert_array_equal(free_sw["old_off"][key], free_sw["save_off"][key])
            np.testing.assert_array_equal(free_sw["old_off"][key], free_sw["train_off"][key])
        for key in _COMMON_KEYS:
            np.testing.assert_array_equal(free_sw["old_off"][key], free_sw["save_off"][key])

        same_runs = {p: run18(roles, marks, outcomes_same, free_noise, meals, p) for p in protos}
        for key in _COMMON_KEYS:
            np.testing.assert_array_equal(same_runs["old_on"][key], same_runs["save_on"][key])
            np.testing.assert_array_equal(same_runs["old_on"][key], same_runs["train_on"][key])
            np.testing.assert_array_equal(same_runs["old_off"][key], same_runs["save_off"][key])
            np.testing.assert_array_equal(same_runs["old_off"][key], same_runs["train_off"][key])
        np.testing.assert_array_equal(same_runs["old_on"]["scored"], same_runs["old_on"]["progress"])
        np.testing.assert_array_equal(same_runs["old_off"]["scored"], same_runs["old_off"]["progress"])

        # No advance changes before room 128 between switched and unchanged K.
        for p in ("old_on", "old_off"):
            for key in (*_COMMON_KEYS, "scored"):
                np.testing.assert_array_equal(free_sw[p][key][:128], same_runs[p][key][:128])

    def test_check_adaptation_audits_old_and_detects_bad_scored(self):
        n = 256
        meals_1 = np.full((n, 3), BASE, dtype=np.float32)

        # World 0: permuted K=1, seen pre-half (odd 3 visits), interleaved switch (t2=133).
        roles0 = np.array([2, 0, 1], dtype=np.int32)
        marks0 = np.where((np.arange(n) % 2) == 0, 1, -1).astype(np.int32)
        n_out0 = np.where((np.arange(n) % 3) == 0, 1, -1).astype(np.int32)
        out0 = np.stack([n_out0, np.zeros(n, dtype=np.int32), marks0], axis=1)
        out0[128:, 1] = -marks0[128:]
        g0 = np.where((np.arange(n) % 2) == 0, 0, 2).astype(np.int32)
        g0[[1, 41, 125, 130, 133, 135, 137]] = 1
        noise0 = forced_noise(g0)

        # World 1: permuted K=2, unseen pre-half K fallback.
        roles1 = np.array([1, 2, 0], dtype=np.int32)
        marks1 = np.ones(n, dtype=np.int32)
        out1 = np.tile(np.array([1, -1, 0], dtype=np.int32), (n, 1))
        out1[128:, 2] = 1
        g1 = np.where((np.arange(n) % 2) == 0, 0, 1).astype(np.int32)
        g1[[129, 132, 134, 136]] = 2
        noise1 = forced_noise(g1)

        # World 2: permuted K=2, synthetic nonzero prior held (k_start=2, t2=131).
        roles2 = np.array([2, 1, 0], dtype=np.int32)
        marks2 = np.ones(n, dtype=np.int32)
        out2 = np.tile(np.array([-1, 1, 1], dtype=np.int32), (n, 1))
        out2[128:, 2] = -1
        g2 = np.where((np.arange(n) % 2) == 0, 0, 1).astype(np.int32)
        g2[[118, 120, 129, 131]] = 2
        noise2 = forced_noise(g2)

        # World 3: permuted K=0, free-choice noise with switch.
        rng = np.random.default_rng(182)
        roles3 = np.array([0, 2, 1], dtype=np.int32)
        marks3 = rng.choice(np.array([-1, 1], dtype=np.int32), size=n)
        out3 = np.stack(
            [np.zeros(n, dtype=np.int32), rng.choice(np.array([-1, 1], dtype=np.int32), size=n), marks3],
            axis=1,
        )
        out3[128:, 0] = marks3[128:]
        noise3 = np.concatenate([rng.gumbel(size=(n, 3)), rng.logistic(size=(n, 1))], axis=1).astype(np.float32)

        worlds = [
            (roles0, marks0, out0, noise0, meals_1),
            (roles1, marks1, out1, noise1, meals_1),
            (roles2, marks2, out2, noise2, meals_1),
            (roles3, marks3, out3, noise3, meals_1),
        ]
        roles_b = np.stack([w[0] for w in worlds], axis=0)
        marks_b = np.stack([w[1] for w in worlds], axis=0)
        out_b = np.stack([w[2] for w in worlds], axis=0)
        noise_b = np.stack([w[3] for w in worlds], axis=0)
        meals_b = np.stack([w[4] for w in worlds], axis=0)

        modes = ("old_on", "old_off", "save_on", "save_off", "train_on", "train_off")
        stacked = {
            m: stack_results([run18(*w, m) for w in worlds])
            for m in modes
        }

        for m in modes:
            err = check_adaptation(roles_b, marks_b, out_b, noise_b, meals_b, m, stacked[m])
            self.assertLessEqual(err, 5e-5, msg=f"mode={m} max_err={err}")

        # Short-horizon audit (T <= 128) for old_on and old_off.
        t_short = 16
        for m in ("old_on", "old_off"):
            short_res = run18(roles0, marks0[:t_short], out0[:t_short], noise0[:t_short], meals_1[:t_short], m)
            err_short = check_adaptation(
                roles0[None], marks0[None, :t_short], out0[None, :t_short],
                noise0[None, :t_short], meals_1[None, :t_short], m,
                {k: v[None] for k, v in short_res.items()},
            )
            self.assertLessEqual(err_short, 5e-5)

        # Bad scored values (replacing scored with ordinary progress) are detected for both old_on and old_off.
        for m in ("old_on", "old_off"):
            bad = dict(stacked[m])
            bad["scored"] = bad["progress"].copy()
            err_bad = check_adaptation(roles_b, marks_b, out_b, noise_b, meals_b, m, bad)
            self.assertGreater(err_bad, 0.15)

        # Single-room perturbation on a non-override room is also reflected in max_err.
        bad_later = dict(stacked["old_on"])
        s_later = bad_later["scored"].copy()
        s_later[0, 137] = np.float32(s_later[0, 137] + np.float32(0.01))
        bad_later["scored"] = s_later
        self.assertGreaterEqual(
            check_adaptation(roles_b, marks_b, out_b, noise_b, meals_b, "old_on", bad_later),
            9e-3,
        )

        # Wrong bonus path (using save_on baseline at room 133 while keeping scored valid) is detected.
        bad_bonus = dict(stacked["old_on"])
        base_bad = bad_bonus["baseline"].copy()
        base_bad[0, 133] = stacked["save_on"]["baseline"][0, 133]
        bad_bonus["baseline"] = base_bad
        self.assertGreater(
            check_adaptation(roles_b, marks_b, out_b, noise_b, meals_b, "old_on", bad_bonus),
            5e-3,
        )

        # Non-finite scored raises AssertionError.
        for bad_val in (np.float32(np.nan), np.float32(np.inf)):
            bad_nf = dict(stacked["old_on"])
            s_nf = bad_nf["scored"].copy()
            s_nf[0, 133] = bad_val
            bad_nf["scored"] = s_nf
            with self.assertRaises(AssertionError):
                check_adaptation(roles_b, marks_b, out_b, noise_b, meals_b, "old_on", bad_nf)

        # Missing scored in old_on/old_off raises ValueError.
        for m in ("old_on", "old_off"):
            missing = {k: v for k, v in stacked[m].items() if k != "scored"}
            with self.assertRaises(ValueError):
                check_adaptation(roles_b, marks_b, out_b, noise_b, meals_b, m, missing)

        # Extra scored in prior modes raises ValueError.
        for m in ("save_on", "train_on"):
            extra = dict(stacked[m])
            extra["scored"] = extra["progress"].copy()
            with self.assertRaises(ValueError):
                check_adaptation(roles_b, marks_b, out_b, noise_b, meals_b, m, extra)

        # Wrong shape or non-float dtype for scored raises ValueError.
        for bad_scored in (
            stacked["old_on"]["scored"][:, :, None],
            stacked["old_on"]["scored"][:, :-1],
            np.zeros_like(stacked["old_on"]["scored"], dtype=np.int32),
            np.zeros_like(stacked["old_on"]["scored"], dtype=np.bool_),
        ):
            bad_meta = dict(stacked["old_on"])
            bad_meta["scored"] = bad_scored
            with self.assertRaises(ValueError):
                check_adaptation(roles_b, marks_b, out_b, noise_b, meals_b, "old_on", bad_meta)


if __name__ == "__main__":
    unittest.main()
