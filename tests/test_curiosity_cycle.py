"""Regression tests for the hand-computed curiosity cycle counterexample.

Demonstrates how a scalar predictor alternating between two known states
(A=1, B=0) with a recency-1 evaluation buffer can accumulate strictly positive
internal learning progress over a closed cycle while returning to its initial
state with zero net improvement on a fixed A/B evaluation set.
"""

from __future__ import annotations

from dataclasses import dataclass
import unittest


@dataclass(frozen=True)
class TrajectorySummary:
    final_p: float
    final_eval_target: float
    initial_internal_loss: float
    final_internal_loss: float
    initial_fixed_loss: float
    final_fixed_loss: float
    internal_positive: float
    internal_signed: float
    fixed_positive: float
    fixed_signed: float
    swap_total: float


def mse_loss(prediction: float, target: float) -> float:
    diff = prediction - target
    return diff * diff


def mean_mse_loss(prediction: float, targets: tuple[float, ...]) -> float:
    return sum(mse_loss(prediction, y) for y in targets) / len(targets)


def sgd_mse_step(prediction: float, target: float, lr: float) -> float:
    grad = 2.0 * (prediction - target)
    return prediction - lr * grad


def run_trajectory(
    *,
    initial_p: float,
    initial_eval_target: float,
    schedule: tuple[tuple[float, tuple[float, ...]], ...],
    lr: float,
    fixed_targets: tuple[float, ...],
) -> TrajectorySummary:
    p = initial_p
    eval_target = initial_eval_target

    initial_internal_loss = mse_loss(p, eval_target)
    initial_fixed_loss = mean_mse_loss(p, fixed_targets)

    internal_positive = 0.0
    internal_signed = 0.0
    fixed_positive = 0.0
    fixed_signed = 0.0
    swap_total = 0.0

    for next_eval_target, train_targets in schedule:
        old_loss = mse_loss(p, eval_target)
        new_loss = mse_loss(p, next_eval_target)
        swap_total += old_loss - new_loss
        eval_target = next_eval_target

        for y_train in train_targets:
            internal_before = mse_loss(p, eval_target)
            fixed_before = mean_mse_loss(p, fixed_targets)

            p = sgd_mse_step(p, y_train, lr)

            internal_after = mse_loss(p, eval_target)
            fixed_after = mean_mse_loss(p, fixed_targets)

            internal_drop = internal_before - internal_after
            fixed_drop = fixed_before - fixed_after

            internal_signed += internal_drop
            if internal_drop > 0.0:
                internal_positive += internal_drop

            fixed_signed += fixed_drop
            if fixed_drop > 0.0:
                fixed_positive += fixed_drop

    return TrajectorySummary(
        final_p=p,
        final_eval_target=eval_target,
        initial_internal_loss=initial_internal_loss,
        final_internal_loss=mse_loss(p, eval_target),
        initial_fixed_loss=initial_fixed_loss,
        final_fixed_loss=mean_mse_loss(p, fixed_targets),
        internal_positive=internal_positive,
        internal_signed=internal_signed,
        fixed_positive=fixed_positive,
        fixed_signed=fixed_signed,
        swap_total=swap_total,
    )


class TestCuriosityCycleCounterexample(unittest.TestCase):
    A = 1.0
    B = 0.0
    INITIAL_P = 0.2
    LR = 0.25
    FIXED_TARGETS = (A, B)

    def test_closed_cycle_counterexample(self) -> None:
        schedule = (
            (self.A, (self.A, self.A)),
            (self.B, (self.B, self.B)),
        )
        result = run_trajectory(
            initial_p=self.INITIAL_P,
            initial_eval_target=self.B,
            schedule=schedule,
            lr=self.LR,
            fixed_targets=self.FIXED_TARGETS,
        )

        self.assertAlmostEqual(result.final_p, 0.2, places=12)
        self.assertAlmostEqual(result.internal_positive, 1.2, places=12)
        self.assertAlmostEqual(result.internal_signed, 1.2, places=12)
        self.assertAlmostEqual(result.fixed_positive, 0.16, places=12)
        self.assertAlmostEqual(result.fixed_signed, 0.0, places=12)
        self.assertAlmostEqual(result.swap_total, -1.2, places=12)
        self.assertAlmostEqual(
            result.internal_signed + result.swap_total, 0.0, places=12
        )

    def test_open_path_telescoping_identity(self) -> None:
        open_schedules = (
            ("swap_to_A_only", ((self.A, ()),)),
            ("A_one_update", ((self.A, (self.A,)),)),
            ("A_two_updates", ((self.A, (self.A, self.A)),)),
            ("A_then_swap_to_B", ((self.A, (self.A, self.A)), (self.B, ()))),
            ("A_then_B_one_update", ((self.A, (self.A, self.A)), (self.B, (self.B,)))),
        )

        for name, schedule in open_schedules:
            with self.subTest(prefix=name):
                result = run_trajectory(
                    initial_p=self.INITIAL_P,
                    initial_eval_target=self.B,
                    schedule=schedule,
                    lr=self.LR,
                    fixed_targets=self.FIXED_TARGETS,
                )

                is_closed = (
                    abs(result.final_p - self.INITIAL_P) < 1e-12
                    and result.final_eval_target == self.B
                )
                self.assertFalse(is_closed)

                self.assertAlmostEqual(
                    result.internal_signed + result.swap_total,
                    result.initial_internal_loss - result.final_internal_loss,
                    places=12,
                )
                self.assertAlmostEqual(
                    result.fixed_signed,
                    result.initial_fixed_loss - result.final_fixed_loss,
                    places=12,
                )


if __name__ == "__main__":
    unittest.main()
