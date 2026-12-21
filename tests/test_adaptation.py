"""Experiment 17A/17B regression tests for zones.rollout."""
import os
import unittest

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import numpy as np

from fluctlight.models import zones

jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)

BASE = np.float32(1.125)
DELTA = np.float32(3.0 / 128.0)
RICH = np.float32(BASE + DELTA)
LEAN = np.float32(BASE - DELTA)

_EXP17_JIT = {}
_BASE_JIT = {}


def run17(roles, marks, outcomes, noise, meals, protocol):
    fn = _EXP17_JIT.get(protocol)
    if fn is None:
        fn = jax.jit(
            lambda r, m, o, z, f: zones.rollout(
                r, m, o, z, "equal", "progress",
                schedule="recent", meals=f, protocol=protocol,
            )
        )
        _EXP17_JIT[protocol] = fn
    return jax.device_get(fn(roles, marks, outcomes, noise, meals))


def run_default(roles, marks, outcomes, noise, ecology, mode, schedule="first"):
    key = (ecology, mode, schedule)
    fn = _BASE_JIT.get(key)
    if fn is None:
        fn = jax.jit(
            lambda r, m, o, z: zones.rollout(r, m, o, z, ecology, mode, schedule=schedule)
        )
        _BASE_JIT[key] = fn
    return jax.device_get(fn(roles, marks, outcomes, noise))


def forced_noise(gates, side_noise=-70.0):
    n = len(gates)
    noise = np.zeros((n, 4), dtype=np.float32)
    noise[np.arange(n), gates] = 70.0
    noise[:, 3] = side_noise
    return noise


def check_conservation(test, res, meals):
    test.assertTrue(res["finite"].all())
    init_food = np.float32(2.0 * np.sum(meals, dtype=np.float64))
    eaten_cum = np.cumsum(res["eaten"], dtype=np.float32)
    spent_cum = np.cumsum(res["spent"], dtype=np.float32)
    np.testing.assert_array_equal(res["food_total"] + eaten_cum, np.full_like(eaten_cum, init_food))
    np.testing.assert_array_equal(
        res["body"] + res["reserve"] + spent_cum, np.float32(8.0) + eaten_cum
    )


class AdaptationTests(unittest.TestCase):
    def test_17b_forced_k_order_off_equivalence_and_no_advance_changes(self):
        n = 256
        roles = np.array([0, 1, 2], dtype=np.int32)
        marks = np.ones(n, dtype=np.int32)
        outcomes = np.tile(np.array([0, 1, -1], dtype=np.int32), (n, 1))
        outcomes_same = outcomes.copy()
        outcomes[128:, 0] = 1
        noise = forced_noise(np.zeros(n, dtype=np.int32))
        meals = np.full((n, 3), BASE, dtype=np.float32)

        runs = {
            p: run17(roles, marks, outcomes, noise, meals, p)
            for p in ("save_on", "save_off", "train_on", "train_off")
        }
        unchanged = {
            p: run17(roles, marks, outcomes_same, noise, meals, p)
            for p in ("save_on", "train_on")
        }

        for r in (*runs.values(), *unchanged.values()):
            check_conservation(self, r, meals)
            self.assertTrue(r["alive"].all())
            np.testing.assert_array_equal(r["gate"], 0)
            np.testing.assert_array_equal(r["visits"][-1], [256, 0, 0])
            np.testing.assert_allclose(
                np.diff(r["loss"], prepend=np.float32(0.0)),
                r["change"] - r["progress"],
                atol=1e-6,
            )

        # No advance changes before room 128 across protocols or future K switch.
        for key in (
            "weights", "gate", "side", "trace", "baseline",
            "theta", "held", "visits", "progress", "error", "loss", "change", "probs",
        ):
            for other in ("save_off", "train_on", "train_off"):
                np.testing.assert_array_equal(runs["save_on"][key][:128], runs[other][key][:128])
            np.testing.assert_array_equal(
                runs["save_on"][key][:128], unchanged["save_on"][key][:128]
            )
            np.testing.assert_array_equal(
                runs["train_on"][key][:128], unchanged["train_on"][key][:128]
            )

        # Unchanged K keeps save_on and train_on identical.
        for key in ("gate", "side", "weights", "probs", "progress", "theta", "held"):
            np.testing.assert_array_equal(unchanged["save_on"][key], unchanged["train_on"][key])

        # First post-switch K visit (room 128): save reserves 1; train updates from stale 0 (-1/16).
        for p in ("save_on", "save_off"):
            r = runs[p]
            self.assertEqual(r["held"][128, 0], np.float32(1.0))
            self.assertEqual(r["theta"][128, 0], np.float32(0.0))
            self.assertEqual(r["progress"][128], np.float32(0.0))
            self.assertEqual(r["theta"][129, 0], np.float32(0.25))
            self.assertEqual(r["progress"][129], np.float32(7.0 / 16.0))
        for p in ("train_on", "train_off"):
            r = runs[p]
            self.assertEqual(r["held"][128, 0], np.float32(0.0))
            self.assertEqual(r["theta"][128, 0], np.float32(0.25))
            self.assertEqual(r["progress"][128], np.float32(-1.0 / 16.0))
            self.assertEqual(r["held"][129, 0], np.float32(1.0))
            self.assertEqual(r["theta"][129, 0], np.float32(0.25))
            self.assertEqual(r["progress"][129], np.float32(0.0))

        # Exact action/policy equivalence between save_off and train_off; weight divergence when on.
        for key in ("gate", "side", "weights", "probs", "trace", "baseline", "body", "reserve"):
            np.testing.assert_array_equal(runs["save_off"][key], runs["train_off"][key])
        rng = np.random.default_rng(170)
        free_noise = np.concatenate(
            [rng.gumbel(size=(n, 3)), rng.logistic(size=(n, 1))], axis=1
        ).astype(np.float32)
        free_save_off = run17(roles, marks, outcomes, free_noise, meals, "save_off")
        free_train_off = run17(roles, marks, outcomes, free_noise, meals, "train_off")
        for key in ("gate", "side", "weights", "probs", "trace", "baseline"):
            np.testing.assert_array_equal(free_save_off[key], free_train_off[key])
        np.testing.assert_array_equal(runs["save_on"]["weights"][:129], runs["save_off"]["weights"][:129])
        self.assertFalse(np.array_equal(runs["save_on"]["weights"][129], runs["save_off"]["weights"][129]))
        self.assertFalse(np.array_equal(runs["train_on"]["weights"][128], runs["train_off"]["weights"][128]))
        self.assertFalse(np.array_equal(runs["save_on"]["weights"][128], runs["train_on"]["weights"][128]))

        # Even pre-switch count on K matches legacy experiment 16 recent schedule exactly.
        legacy = run_default(roles, marks, outcomes, noise, "equal", "progress", schedule="recent")
        for key in ("gate", "side", "weights", "theta", "held", "progress", "loss", "change"):
            np.testing.assert_array_equal(runs["save_on"][key], legacy[key])

    def test_17b_unseen_k_saves_first_and_skipped_visits_multiple_gates(self):
        n = 256
        marks = np.ones(n, dtype=np.int32)
        meals = np.full((n, 3), BASE, dtype=np.float32)

        # Case A: K is gate 1, never visited pre-switch, skipped at rooms 128-129 & 131.
        roles_a = np.array([2, 0, 1], dtype=np.int32)
        outcomes_a = np.tile(np.array([-1, 0, 1], dtype=np.int32), (n, 1))
        outcomes_a[128:, 1] = 1
        gates_a = np.full(n, 2, dtype=np.int32)
        gates_a[[130, 132]] = 1
        noise_a = forced_noise(gates_a)

        save_a = run17(roles_a, marks, outcomes_a, noise_a, meals, "save_on")
        train_a = run17(roles_a, marks, outcomes_a, noise_a, meals, "train_on")
        for key in ("gate", "side", "weights", "theta", "held", "visits", "progress", "loss"):
            np.testing.assert_array_equal(train_a[key], save_a[key])
        self.assertEqual(train_a["visits"][127, 1], 0)
        self.assertEqual(train_a["held"][130, 1], np.float32(1.0))
        self.assertEqual(train_a["theta"][130, 1], np.float32(0.0))
        self.assertEqual(train_a["progress"][130], np.float32(0.0))
        self.assertEqual(train_a["theta"][132, 1], np.float32(0.25))
        self.assertEqual(train_a["progress"][132], np.float32(7.0 / 32.0))

        # Case B: K is gate 2 with odd (3) pre-switch visits, skipped at 128-129, 131, 133.
        roles_b = np.array([1, 2, 0], dtype=np.int32)
        outcomes_b = np.tile(np.array([1, -1, 0], dtype=np.int32), (n, 1))
        outcomes_b[128:, 2] = 1
        gates_b = np.zeros(n, dtype=np.int32)
        gates_b[[125, 126, 127, 130, 132, 134]] = 2
        noise_b = forced_noise(gates_b)

        save_b = run17(roles_b, marks, outcomes_b, noise_b, meals, "save_on")
        train_b = run17(roles_b, marks, outcomes_b, noise_b, meals, "train_on")
        # Non-K visits at rooms 128-129 stay unaffected and identical between schedules.
        for key in ("weights", "theta", "held", "progress", "visits"):
            np.testing.assert_array_equal(save_b[key][:130], train_b[key][:130])
        self.assertEqual(save_b["visits"][127, 2], 3)
        # First post-switch K visit at 130: save_on overrides odd count and saves; train_on trains.
        self.assertEqual(save_b["held"][130, 2], np.float32(1.0))
        self.assertEqual(save_b["theta"][130, 2], np.float32(0.0))
        self.assertEqual(save_b["progress"][130], np.float32(0.0))
        self.assertEqual(train_b["held"][130, 2], np.float32(0.0))
        self.assertEqual(train_b["theta"][130, 2], np.float32(0.25))
        self.assertEqual(train_b["progress"][130], np.float32(-1.0 / 32.0))
        # Skipped room 131 leaves K predictor state intact.
        self.assertEqual(save_b["theta"][131, 2], save_b["theta"][130, 2])
        self.assertEqual(train_b["theta"][131, 2], train_b["theta"][130, 2])
        # Second (132) and third (134) post-switch K visits alternate properly.
        self.assertEqual(save_b["theta"][132, 2], np.float32(0.25))
        self.assertEqual(save_b["progress"][132], np.float32(7.0 / 32.0))
        self.assertEqual(train_b["held"][132, 2], np.float32(1.0))
        self.assertEqual(train_b["theta"][132, 2], np.float32(0.25))
        self.assertEqual(train_b["progress"][132], np.float32(0.0))
        self.assertEqual(save_b["theta"][134, 2], np.float32(0.25))
        self.assertEqual(save_b["progress"][134], np.float32(0.0))
        self.assertEqual(train_b["theta"][134, 2], np.float32(0.4375))
        self.assertEqual(train_b["progress"][134], np.float32(63.0 / 512.0))

    def test_17a_stop_vs_adapt_flip_meals(self):
        n = 256
        rng = np.random.default_rng(17)
        roles = np.array([0, 1, 2], dtype=np.int32)
        marks = rng.choice(np.array([-1, 1], dtype=np.int32), size=n)
        outcomes = np.stack(
            [np.zeros(n, dtype=np.int32), marks, rng.choice(np.array([-1, 1], dtype=np.int32), size=n)],
            axis=1,
        )
        noise = np.concatenate(
            [rng.gumbel(size=(n, 3)), rng.logistic(size=(n, 1))], axis=1
        ).astype(np.float32)
        meals = np.empty((n, 3), dtype=np.float32)
        meals[:128] = [LEAN, RICH, BASE]
        meals[128:] = [RICH, LEAN, BASE]
        np.testing.assert_array_equal(2.0 * meals.sum(axis=1), np.full(n, np.float32(6.75)))

        adapt = run17(roles, marks, outcomes, noise, meals, "adapt")
        stop = run17(roles, marks, outcomes, noise, meals, "stop")

        for r in (adapt, stop):
            check_conservation(self, r, meals)
            self.assertTrue(r["alive"].all())
            np.testing.assert_array_equal(r["eaten"], meals[np.arange(n), r["gate"]])
            np.testing.assert_array_equal(r["spent"], np.full(n, BASE, dtype=np.float32))

        # Exact prefix match before room 128.
        for key in ("weights", "gate", "side", "trace", "baseline", "theta", "held", "body", "probs"):
            np.testing.assert_array_equal(adapt[key][:128], stop[key][:128])

        # Stop freezes both gate and side weights from room 128 onward; adapt updates both.
        frozen = np.broadcast_to(stop["weights"][127], (128, 6))
        np.testing.assert_array_equal(stop["weights"][128:], frozen)
        np.testing.assert_array_equal(
            stop["probs"][128:], np.broadcast_to(stop["probs"][128], (128, 3))
        )
        self.assertEqual(int(stop["clips"][128:].sum()), 0)
        self.assertFalse(np.array_equal(adapt["weights"][128, :3], stop["weights"][127, :3]))
        self.assertFalse(np.array_equal(adapt["weights"][128, 3:], stop["weights"][127, 3:]))

        # Stop still eats, updates trace/baseline, and runs predictor with beta=0.
        self.assertFalse(np.array_equal(stop["trace"][128:], np.broadcast_to(stop["trace"][127], (128, 6))))
        self.assertFalse(np.array_equal(stop["baseline"][128:], np.full(128, stop["baseline"][127])))
        self.assertEqual(int(stop["visits"][-1].sum()), 256)
        self.assertFalse(np.array_equal(stop["theta"][128:], np.broadcast_to(stop["theta"][127], (128, 3))))

        adapt_zero = run17(roles, marks, np.zeros_like(outcomes), noise, meals, "adapt")
        stop_zero = run17(roles, marks, np.zeros_like(outcomes), noise, meals, "stop")
        for a, b in ((adapt, adapt_zero), (stop, stop_zero)):
            for key in ("gate", "side", "weights", "body", "reserve", "eaten", "trace", "baseline"):
                np.testing.assert_array_equal(a[key], b[key])

    def test_17a_worst_lean_survival_and_all_rich_saturation(self):
        n = 256
        roles = np.array([0, 1, 2], dtype=np.int32)
        marks = np.ones(n, dtype=np.int32)
        outcomes = np.tile(np.array([0, 1, -1], dtype=np.int32), (n, 1))
        noise = forced_noise(np.zeros(n, dtype=np.int32))

        lean_meals = np.full((n, 3), LEAN, dtype=np.float32)
        lean = run17(roles, marks, outcomes, noise, lean_meals, "adapt")
        check_conservation(self, lean, lean_meals)
        self.assertTrue(lean["alive"].all())
        self.assertEqual(lean["reserve"][189], np.float32(2.0))
        self.assertEqual(lean["reserve"][190], np.float32(254.0 / 128.0))
        self.assertEqual(lean["body"][-1], np.float32(197.0 / 128.0))
        self.assertEqual(lean["reserve"][-1], np.float32(59.0 / 128.0))
        self.assertEqual(lean["body"][-1] + lean["reserve"][-1], np.float32(2.0))

        rich_meals = np.full((n, 3), RICH, dtype=np.float32)
        rich = run17(roles, marks, outcomes, noise, rich_meals, "adapt")
        check_conservation(self, rich, rich_meals)
        self.assertTrue(rich["alive"].all())
        self.assertEqual(rich["reserve"][145], np.float32(2.0))
        self.assertEqual(rich["reserve"][146], np.float32(257.0 / 128.0))
        np.testing.assert_array_equal(rich["body"][146:], np.full(110, np.float32(1208.0 / 128.0)))
        self.assertEqual(rich["reserve"][-1], np.float32(584.0 / 128.0))
        self.assertEqual(rich["body"][-1] + rich["reserve"][-1], np.float32(14.0))

    def test_invalid_protocol_and_meal_dimensions(self):
        n = 8
        roles = np.array([0, 1, 2], dtype=np.int32)
        marks = np.ones(n, dtype=np.int32)
        outcomes = np.tile(np.array([0, 1, -1], dtype=np.int32), (n, 1))
        noise = np.zeros((n, 4), dtype=np.float32)
        good_meals = np.full((n, 3), BASE, dtype=np.float32)

        bad_cases = [
            dict(ecology="equal", mode="progress", schedule="recent", meals=good_meals, protocol="bad"),
            dict(ecology="equal", mode="progress", schedule="recent", meals=None, protocol="adapt"),
            dict(ecology="equal", mode="progress", schedule="recent", meals=good_meals, protocol=None),
            dict(ecology="equal", mode="progress", schedule="recent", meals=good_meals[:-1], protocol="adapt"),
            dict(ecology="equal", mode="progress", schedule="recent", meals=good_meals[:, :2], protocol="adapt"),
            dict(ecology="equal", mode="progress", schedule="recent", meals=good_meals[:, :, None], protocol="adapt"),
            dict(ecology="risk", mode="progress", schedule="recent", meals=good_meals, protocol="adapt"),
            dict(ecology="equal", mode="off", schedule="recent", meals=good_meals, protocol="adapt"),
            dict(ecology="equal", mode="progress", schedule="first", meals=good_meals, protocol="save_on"),
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                zones.rollout(roles, marks, outcomes, noise, **kwargs)

    def test_exp15_and_exp16_default_no_regression(self):
        # Experiment 16: equal + recent vs sparse without meals/protocol.
        roles = np.array([0, 1, 2], dtype=np.int32)
        marks6 = np.ones(6, dtype=np.int32)
        outcomes6 = np.tile(np.array([0, 1, -1], dtype=np.int32), (6, 1))
        outcomes6[3:, 0] = 1
        noise6 = forced_noise(np.zeros(6, dtype=np.int32))
        rec = run_default(roles, marks6, outcomes6, noise6, "equal", "progress", schedule="recent")
        spa = run_default(roles, marks6, outcomes6, noise6, "equal", "progress", schedule="sparse")
        np.testing.assert_array_equal(rec["theta"][:, 0], [0, 0, 0, 0.25, 0.25, 0.4375])
        np.testing.assert_array_equal(rec["held"][:, 0], [0, 0, 0, 0, 1, 1])
        np.testing.assert_array_equal(spa["held"], 0)
        self.assertEqual(rec["progress"][3], np.float32(-0.0625))
        self.assertGreater(rec["progress"][5], 0.0)
        self.assertLess(spa["progress"][5], 0.0)

        # Experiment 15B: risk + default schedule="first" without meals/protocol.
        marks3 = np.ones(3, dtype=np.int32)
        outcomes3 = np.tile(np.array([0, 1, -1], dtype=np.int32), (3, 1))
        noise_u_right = forced_noise(np.ones(3, dtype=np.int32), side_noise=70.0)
        risk = run_default(roles, marks3, outcomes3, noise_u_right, "risk", "progress")
        self.assertTrue(risk["finite"].all())
        np.testing.assert_array_equal(risk["eaten"], [2.0, 2.0, 2.0])
        np.testing.assert_array_equal(risk["theta"][:, 1], [0.0, 0.25, 0.4375])
        np.testing.assert_array_equal(risk["held"][:, 1], [1.0, 1.0, 1.0])
        self.assertEqual(risk["progress"][1], np.float32(7.0 / 16.0))
        self.assertEqual(risk["progress"][2], np.float32(63.0 / 256.0))
        self.assertEqual(risk["food_total"][-1], np.float32(3 * 6.25 - 6.0))


if __name__ == "__main__":
    unittest.main()
