"""Regression checks for the historical lesion endpoint and its unlesioned copy."""
import os
from unittest import TestCase, mock

import numpy as np

from scripts import exp02_flow_lenia as flow


class ShamTests(TestCase):
    def test_flag_is_optional_and_conflicts_are_explicit(self):
        with mock.patch.dict(os.environ, {"XLA_FLAGS": "--other=true"}):
            self.assertFalse(flow.configure_determinism(False))
            self.assertTrue(flow.configure_determinism(True))
            self.assertTrue(flow.configure_determinism(True))
            self.assertEqual(os.environ["XLA_FLAGS"].count("--xla_gpu_deterministic_ops"), 1)
            self.assertIn("--other=true", os.environ["XLA_FLAGS"])
            os.environ["XLA_FLAGS"] = "--xla_gpu_deterministic_ops=false"
            with self.assertRaises(ValueError):
                flow.configure_determinism(True)

    def test_both_copies_skip_the_branch_step(self):
        calls = []
        def move(a):
            calls.append(a.shape)
            return flow.jnp.roll(a, 1, axis=1)

        report = flow.run_seed(1, 32, 32, move, lambda x: x, 3, 12, 0.05, False)
        self.assertEqual(len(calls), 2 + 2 * 11)
        rows = report["rows"]
        self.assertEqual(len(rows), 15)
        self.assertAlmostEqual(rows[2]["flow_mass"], rows[3]["flow_intact_mass"], places=3)
        self.assertLess(rows[3]["flow_mass"], rows[3]["flow_intact_mass"])
        self.assertAlmostEqual(rows[2]["flow_morph_sim"], rows[3]["flow_intact_sim"])
        self.assertTrue(all(np.isfinite(r["flow_intact_sim"]) for r in rows))
        delta = rows[-1]["flow_morph_sim"] - rows[-1]["flow_intact_sim"]
        self.assertEqual(report["summary"]["flow_sim_end_lesion_minus_intact"], round(delta, 4))
        self.assertEqual(report["summary"]["flow_shape_repaired"],
                         rows[-1]["flow_morph_sim"] > rows[3]["flow_morph_sim"])

    def test_invalid_sham_is_not_ignored(self):
        calls = []
        def step(a):
            calls.append(1)
            return a if len(calls) != 2 else a * flow.jnp.nan

        with self.assertRaisesRegex(FloatingPointError, "intact"):
            flow.run_seed(1, 32, 32, step, lambda x: x, 1, 12, 0.05, False)
