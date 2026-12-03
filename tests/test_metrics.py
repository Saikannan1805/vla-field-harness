"""Tests for the statistics.

These are the numbers that go in a report someone else will act on, so they are
checked against hand-computed values rather than against whatever the code
happened to return when it was written.
"""

from __future__ import annotations

import numpy as np
import pytest

from vla_harness.core import FailureMode, Trajectory
from vla_harness.metrics import (
    DegradationCurve,
    compute_latency,
    compute_smoothness,
    compute_success,
    required_episodes,
    wilson_interval,
)


def make_trajectory(
    success: bool = True,
    actions: list | None = None,
    latencies: list[float] | None = None,
    failure_mode: FailureMode = FailureMode.SUCCESS,
    severity: float = 0.0,
) -> Trajectory:
    return Trajectory(
        episode_id="t",
        task="reach",
        instruction="go",
        policy_name="p",
        perturbation_name="clean",
        severity=severity,
        seed=0,
        actions=[np.asarray(a, dtype=np.float32) for a in (actions or [[0.0, 0.0]])],
        latencies_ms=latencies if latencies is not None else [1.0],
        success=success,
        failure_mode=FailureMode.SUCCESS if success else failure_mode,
    )


class TestWilson:
    def test_known_value(self) -> None:
        """8 of 10 gives roughly [49.0%, 94.3%] at 95 percent confidence."""
        low, high = wilson_interval(8, 10)
        assert low == pytest.approx(0.490, abs=0.005)
        assert high == pytest.approx(0.943, abs=0.005)

    def test_bounds_stay_valid_at_the_extremes(self) -> None:
        """The normal approximation goes outside [0, 1] here. Wilson must not."""
        for successes, attempts in ((0, 5), (5, 5), (0, 1), (1, 1)):
            low, high = wilson_interval(successes, attempts)
            assert 0.0 <= low <= high <= 1.0

    def test_interval_narrows_with_more_samples(self) -> None:
        narrow = wilson_interval(80, 100)
        wide = wilson_interval(8, 10)
        assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])

    def test_zero_attempts_is_not_an_error(self) -> None:
        assert wilson_interval(0, 0) == (0.0, 0.0)


class TestSuccess:
    def test_rate_and_counts(self) -> None:
        trajectories = [make_trajectory(success=True) for _ in range(7)]
        trajectories += [
            make_trajectory(success=False, failure_mode=FailureMode.TIMEOUT)
            for _ in range(3)
        ]
        stats = compute_success(trajectories)
        assert stats.rate == pytest.approx(0.7)
        assert stats.successes == 7
        assert stats.attempts == 10
        assert stats.failure_counts == {"timeout": 3}

    def test_env_errors_leave_the_denominator(self) -> None:
        """An infrastructure crash must not be charged against the policy."""
        trajectories = [make_trajectory(success=True) for _ in range(5)]
        trajectories += [
            make_trajectory(success=False, failure_mode=FailureMode.ENV_ERROR)
            for _ in range(5)
        ]
        stats = compute_success(trajectories)
        assert stats.attempts == 5
        assert stats.rate == pytest.approx(1.0)
        assert stats.excluded_errors == 5

    def test_significance_requires_separation(self) -> None:
        high = compute_success([make_trajectory(True) for _ in range(50)])
        low = compute_success([make_trajectory(False) for _ in range(50)])
        assert high.significantly_differs_from(low)

        a = compute_success(
            [make_trajectory(i < 6) for i in range(10)]
        )
        b = compute_success(
            [make_trajectory(i < 5) for i in range(10)]
        )
        assert not a.significantly_differs_from(b)

    def test_required_episodes_scales_with_precision(self) -> None:
        assert required_episodes(0.5, 0.20) > required_episodes(0.5, 0.40)
        # A 50 percent rate is the hardest case to pin down.
        assert required_episodes(0.5, 0.2) >= required_episodes(0.9, 0.2)


class TestLatency:
    def test_percentiles(self) -> None:
        samples = [float(x) for x in range(1, 101)]
        stats = compute_latency([make_trajectory(latencies=samples)])
        assert stats.median_ms == pytest.approx(50.5)
        assert stats.p95_ms == pytest.approx(95.05, abs=0.5)
        assert stats.max_ms == pytest.approx(100.0)

    def test_zero_latency_steps_are_excluded(self) -> None:
        """Cached chunk steps record zero and would halve the reported cost."""
        stats = compute_latency(
            [make_trajectory(latencies=[10.0, 0.0, 0.0, 0.0, 10.0])]
        )
        assert stats.n_forward_passes == 2
        assert stats.median_ms == pytest.approx(10.0)

    def test_chunking_raises_sustainable_rate(self) -> None:
        samples = [20.0] * 10
        single = compute_latency([make_trajectory(latencies=samples)], chunk_horizon=1)
        chunked = compute_latency([make_trajectory(latencies=samples)], chunk_horizon=10)
        assert single.sustainable_hz == pytest.approx(50.0)
        assert chunked.sustainable_hz == pytest.approx(500.0)

    def test_targets_judged_on_tail_not_median(self) -> None:
        """A good median with a bad tail must not pass a control-rate target."""
        latencies = [5.0] * 95 + [500.0] * 5
        stats = compute_latency([make_trajectory(latencies=latencies)])
        assert stats.median_ms < 10.0
        assert not stats.meets(100.0)


class TestSmoothness:
    def test_constant_actions_have_no_delta(self) -> None:
        stats = compute_smoothness(
            [make_trajectory(actions=[[0.5, 0.5]] * 10)]
        )
        assert stats.mean_step_delta == pytest.approx(0.0)
        assert stats.mean_jerk == pytest.approx(0.0)

    def test_saturation_detected(self) -> None:
        stats = compute_smoothness([make_trajectory(actions=[[1.0, -1.0]] * 5)])
        assert stats.saturation_rate == pytest.approx(1.0)

    def test_chunk_seam_measured(self) -> None:
        """A jump every replan must show up as a discontinuity above 1.0.

        Smooth within the chunk, then a large step at the boundary. This is the
        signature of a policy executing a plan made for a world that moved.
        """
        actions = []
        for chunk in range(4):
            base = chunk * 1.0
            actions.extend([[base + 0.01 * i, 0.0] for i in range(5)])
        stats = compute_smoothness([make_trajectory(actions=actions)], replan_every=5)
        assert stats.discontinuity_ratio is not None
        assert stats.discontinuity_ratio > 5.0

    def test_no_seam_reported_without_chunking(self) -> None:
        stats = compute_smoothness([make_trajectory(actions=[[0.1, 0.2]] * 10)])
        assert stats.discontinuity_ratio is None


class TestDegradation:
    def _curve(self, rates: list[float], n: int = 100) -> DegradationCurve:
        severities = tuple(i / (len(rates) - 1) for i in range(len(rates)))
        stats = tuple(
            compute_success([make_trajectory(i < round(rate * n)) for i in range(n)])
            for rate in rates
        )
        return DegradationCurve("p", "x", severities, stats)

    def test_flat_curve_has_full_retention(self) -> None:
        curve = self._curve([1.0, 1.0, 1.0, 1.0, 1.0])
        assert curve.retention == pytest.approx(1.0)
        assert curve.robustness_area == pytest.approx(1.0, abs=0.01)
        assert curve.breaking_point() is None

    def test_collapse_has_zero_retention(self) -> None:
        curve = self._curve([1.0, 0.0, 0.0, 0.0, 0.0])
        assert curve.retention == pytest.approx(0.0)
        assert curve.robustness_area < 0.2

    def test_breaking_point_interpolates_between_measurements(self) -> None:
        """The crossing must not be quantized to the severity ladder."""
        curve = self._curve([1.0, 1.0, 0.4, 0.0, 0.0])
        bp = curve.breaking_point(threshold=0.5)
        assert bp is not None
        assert 0.25 < bp < 0.5

    def test_zero_baseline_yields_no_claims(self) -> None:
        """A policy that cannot do the task clean has no robustness to report."""
        curve = self._curve([0.0, 0.0, 0.0])
        assert curve.retention == 0.0
        assert curve.robustness_area == 0.0
        assert curve.breaking_point() is None

    def test_small_drop_at_small_n_is_not_significant(self) -> None:
        curve = self._curve([0.6, 0.55, 0.5], n=10)
        assert not curve.is_significant()
