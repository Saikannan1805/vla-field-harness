"""Success rate with honest uncertainty.

A bare success rate over 20 episodes is close to meaningless, and most VLA
result tables report exactly that. Every rate this module produces carries a
Wilson score interval so a reader can tell a real gap from sampling noise, and
so the report can refuse to claim a difference that the sample size cannot
support.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from vla_harness.core import FailureMode, Trajectory


@dataclass(frozen=True, slots=True)
class SuccessStats:
    """Success rate over a set of episodes with a confidence interval."""

    successes: int
    attempts: int
    rate: float
    ci_low: float
    ci_high: float
    failure_counts: dict[str, int]
    excluded_errors: int

    @property
    def ci_width(self) -> float:
        """Width of the confidence interval. A proxy for whether n is enough."""
        return self.ci_high - self.ci_low

    def significantly_differs_from(self, other: SuccessStats) -> bool:
        """True when the two Wilson intervals do not overlap.

        A conservative test, and deliberately so. Non-overlapping intervals
        imply a significant difference, while overlapping ones do not prove
        equivalence. Used by the report to decide which gaps to call out.
        """
        return self.ci_high < other.ci_low or other.ci_high < self.ci_low

    def summary(self) -> str:
        """One-line rendering for tables and logs."""
        return (
            f"{self.rate:.1%} [{self.ci_low:.1%}, {self.ci_high:.1%}] "
            f"(n={self.attempts})"
        )


def wilson_interval(
    successes: int, attempts: int, z: float = 1.96
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation because success rates here sit near
    0 or 1 often enough that the normal interval produces bounds outside
    ``[0, 1]`` and badly wrong coverage at small n.

    Args:
        successes: Number of successful episodes.
        attempts: Total episodes considered.
        z: Standard normal quantile. 1.96 gives a 95 percent interval.

    Returns:
        Lower and upper bounds, both clipped to ``[0, 1]``.
    """
    if attempts <= 0:
        return (0.0, 0.0)
    p = successes / attempts
    denom = 1.0 + z**2 / attempts
    center = (p + z**2 / (2 * attempts)) / denom
    margin = (
        z * math.sqrt(p * (1 - p) / attempts + z**2 / (4 * attempts**2)) / denom
    )
    return (max(0.0, center - margin), min(1.0, center + margin))


def compute_success(
    trajectories: list[Trajectory], z: float = 1.96
) -> SuccessStats:
    """Success rate over episodes, excluding environment errors.

    Episodes that failed because the simulator or adapter raised are counted
    separately and kept out of the denominator. Charging an infrastructure crash
    against a policy's success rate makes a flaky environment look like a weak
    model, and that mistake compounds across a large grid.
    """
    usable = [t for t in trajectories if t.failure_mode != FailureMode.ENV_ERROR]
    excluded = len(trajectories) - len(usable)

    successes = sum(1 for t in usable if t.success)
    attempts = len(usable)
    rate = successes / attempts if attempts else 0.0
    low, high = wilson_interval(successes, attempts, z=z)

    counts = Counter(
        t.failure_mode.value for t in usable if not t.success
    )
    return SuccessStats(
        successes=successes,
        attempts=attempts,
        rate=rate,
        ci_low=low,
        ci_high=high,
        failure_counts=dict(counts),
        excluded_errors=excluded,
    )


def required_episodes(
    expected_rate: float, target_ci_width: float = 0.20, z: float = 1.96
) -> int:
    """Episodes needed to pin a success rate to a given interval width.

    Answers the question people skip before launching a grid. At an expected
    rate near 0.5 and a target width of 0.2, this returns roughly 96 episodes
    per condition, which is usually far more than the 10 or 20 that get run.

    Args:
        expected_rate: Prior guess at the success rate.
        target_ci_width: Desired total width of the interval.
        z: Standard normal quantile.
    """
    p = min(max(expected_rate, 1e-3), 1 - 1e-3)
    half = target_ci_width / 2.0
    return max(1, math.ceil(p * (1 - p) * (z / half) ** 2))
