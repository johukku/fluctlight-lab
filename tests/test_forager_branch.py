"""Post-hoc mechanistic diagnostic of seed-7 action branching (no external reward).

Diagnostic only: not a claim of success or generalization.
"""
from __future__ import annotations

import unittest

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")

from fluctlight.dynamics import phase1 as p
from fluctlight.models import forager as f

BRANCH_STEP = 15


def _seed7_inputs() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    food = ((rng.random((16, 16)) < 0.2) * 3).astype(np.float32)
    food[8, 8] = 0.0
    noise = rng.gumbel(size=(96, 5)).astype(np.float32)
    return food, noise


def _run_branch_rollouts() -> tuple[np.ndarray, dict[str, dict[str, jax.Array]]]:
    food, noise = _seed7_inputs()
    reflex = f.rollout(food, noise, "reflex")
    learn = f.rollout(food, noise, "learn")

    w3 = np.float32(learn["weights"][BRANCH_STEP - 1, 3])
    noise_learn_swap = noise.copy()
    noise_learn_swap[BRANCH_STEP, p.EAT] -= w3
    noise_reflex_swap = noise.copy()
    noise_reflex_swap[BRANCH_STEP, p.EAT] += w3

    learn_swap = f.rollout(food, noise_learn_swap, "learn")
    reflex_swap = f.rollout(food, noise_reflex_swap, "reflex")
    return noise, {
        "reflex": reflex,
        "learn": learn,
        "reflex_swap": reflex_swap,
        "learn_swap": learn_swap,
    }


def _totals(out: dict[str, jax.Array]) -> dict[str, float | int]:
    return {
        "eaten": float(np.sum(np.asarray(out["eaten"], dtype=np.float32))),
        "alive_actions": int(np.sum(np.asarray(out["action"]) >= 0)),
    }


def branch_totals() -> dict[str, dict[str, float | int]]:
    """Return cumulative eaten and alive action counts for original and swapped rollouts."""
    _, outs = _run_branch_rollouts()
    return {name: _totals(out) for name, out in outs.items()}


class TestForagerBranch(unittest.TestCase):
    def test_seed7_branch_mechanism_and_swap(self) -> None:
        noise, outs = _run_branch_rollouts()
        reflex = outs["reflex"]
        learn = outs["learn"]
        reflex_swap = outs["reflex_swap"]
        learn_swap = outs["learn_swap"]

        np.testing.assert_array_equal(
            np.asarray(reflex["action"][:BRANCH_STEP]),
            np.asarray(learn["action"][:BRANCH_STEP]),
        )

        prev = BRANCH_STEP - 1
        self.assertTrue(bool(reflex["alive"][prev]))
        self.assertTrue(bool(learn["alive"][prev]))
        self.assertLess(float(reflex["body"][prev]), f.BODY_SCALE)
        self.assertLess(float(learn["body"][prev]), f.BODY_SCALE)
        self.assertFalse(bool(reflex["seen_here"][BRANCH_STEP]))
        self.assertFalse(bool(reflex["seen_adj"][BRANCH_STEP]))
        self.assertFalse(bool(learn["seen_here"][BRANCH_STEP]))
        self.assertFalse(bool(learn["seen_adj"][BRANCH_STEP]))
        self.assertEqual(int(reflex["action"][BRANCH_STEP]), p.DOWN)
        self.assertEqual(int(learn["action"][BRANCH_STEP]), p.EAT)
        self.assertEqual(float(learn["eaten"][BRANCH_STEP]), 0.0)

        y_prev, x_prev = int(learn["y"][prev]), int(learn["x"][prev])
        self.assertEqual((int(reflex["y"][prev]), int(reflex["x"][prev])), (y_prev, x_prev))
        food3, wall3 = p.observe(
            p.initial(
                jnp.zeros((16, 16), dtype=jnp.float32),
                jnp.array([y_prev, x_prev], dtype=jnp.int32),
            )
        )
        x_feat = f.features(food3, wall3, learn["body"][prev], learn["reserve"][prev])
        w_learn = learn["weights"][prev]
        w_reflex = reflex["weights"][prev]
        logits_learn = np.asarray(x_feat @ w_learn)
        logits_reflex = np.asarray(x_feat @ w_reflex)

        np.testing.assert_allclose(logits_learn[:4], 0.0, atol=1e-6)
        np.testing.assert_allclose(logits_reflex, 0.0, atol=1e-6)
        self.assertAlmostEqual(float(w_reflex[3]), 0.0, places=6)
        self.assertAlmostEqual(float(logits_learn[p.EAT]), float(w_learn[3]), places=6)
        self.assertGreater(
            float(w_learn[3]),
            float(noise[BRANCH_STEP, p.DOWN] - noise[BRANCH_STEP, p.EAT]),
        )

        np.testing.assert_array_equal(
            np.asarray(learn_swap["action"][:BRANCH_STEP]),
            np.asarray(learn["action"][:BRANCH_STEP]),
        )
        np.testing.assert_array_equal(
            np.asarray(reflex_swap["action"][:BRANCH_STEP]),
            np.asarray(reflex["action"][:BRANCH_STEP]),
        )
        self.assertEqual(int(learn_swap["action"][BRANCH_STEP]), p.DOWN)
        self.assertEqual(int(reflex_swap["action"][BRANCH_STEP]), p.EAT)

    def test_branch_totals_keys(self) -> None:
        totals = branch_totals()
        self.assertEqual(set(totals.keys()), {"reflex", "learn", "reflex_swap", "learn_swap"})
        for stats in totals.values():
            self.assertEqual(set(stats.keys()), {"eaten", "alive_actions"})
            self.assertIsInstance(stats["eaten"], float)
            self.assertIsInstance(stats["alive_actions"], int)


if __name__ == "__main__":
    unittest.main()
