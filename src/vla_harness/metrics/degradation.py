"""Robustness curves: how success falls as a perturbation gets worse.

The headline object of the whole harness. For one policy on one perturbation
axis, success rate is measured at a ladder of severities and the resulting curve
is reduced to three numbers a reader can compare across models:

``retention``
    Success at full severity as a fraction of the clean baseline. Blunt, and
    the first thing anyone asks.

``robustness_area``
    Normalized area under the curve. Rewards a policy that holds up across the
    whole range rather than one that survives to the last point and collapses.

``breaking_point``
    Severity at which success first falls below a fraction of baseline, found
    by linear interpolation between measured points. The operationally useful
    number: how bad conditions can get before the robot stops working.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vla_harness.metrics.success import SuccessStats


@dataclass(frozen=True, slots=True)
class DegradationCurve:
    """Success rate against perturbation severity for one policy and axis."""

    policy_name: str
    perturbation_name: str
    severities: tuple[float, ...]
    stats: tuple[SuccessStats, ...]

    @property
    def rates(self) -> tuple[float, ...]:
        return tuple(s.rate for s in self.stats)

    @property
    def baseline_rate(self) -> float:
        """Success at severity 0. Zero when the baseline was not measured."""
        for severity, stat in zip(self.severities, self.stats, strict=True):
            if severity == 0.0:
                return stat.rate
        return 0.0

    @property
    def final_rate(self) -> float:
        """Success at the highest measured severity."""
        return self.stats[-1].rate if self.stats else 0.0

    @property
    def retention(self) -> float:
        """Final success as a fraction of baseline, clipped to ``[0, 1]``.

        Returns 0.0 when the baseline itself was zero, since a policy that could
        not do the task cleanly has no robustness to report.
        """
        base = self.baseline_rate
        if base <= 0:
            return 0.0
        return min(1.0, self.final_rate / base)

    @property
    def robustness_area(self) -> float:
        """Trapezoidal area under the normalized curve.

        Success is divided by the baseline and severity is normalized to
        ``[0, 1]``, so 1.0 means no degradation anywhere and 0.0 means the
        policy fails the moment the perturbation is applied. Comparable across
        axes with different severity ladders.
        """
        base = self.baseline_rate
        if base <= 0 or len(self.severities) < 2:
            return 0.0
        x = np.asarray(self.severities, dtype=np.float64)
        y = np.clip(np.asarray(self.rates, dtype=np.float64) / base, 0.0, 1.0)
        span = x[-1] - x[0]
        if span <= 0:
            return float(y.mean())
        return float(np.trapezoid(y, x) / span)

    def breaking_point(self, threshold: float = 0.5) -> float | None:
        """Severity at which success first drops below ``threshold`` of baseline.

        Linearly interpolates between the two bracketing measurements, so the
        answer is not quantized to the severity ladder.

        Returns:
            The interpolated severity, or None when the curve never crosses.
        """
        base = self.baseline_rate
        if base <= 0:
            return None
        target = threshold * base

        for i in range(1, len(self.stats)):
            prev_rate = self.stats[i - 1].rate
            curr_rate = self.stats[i].rate
            if prev_rate >= target > curr_rate:
                span = prev_rate - curr_rate
                if span <= 1e-12:
                    return self.severities[i]
                frac = (prev_rate - target) / span
                lo, hi = self.severities[i - 1], self.severities[i]
                return float(lo + frac * (hi - lo))
        return None

    def is_significant(self) -> bool:
        """Whether the drop from baseline to full severity clears sampling noise.

        Guards the report against calling a policy brittle on the strength of a
        difference that 20 episodes per cell cannot resolve.
        """
        if len(self.stats) < 2:
            return False
        baseline = next(
            (s for sev, s in zip(self.severities, self.stats, strict=True) if sev == 0.0),
            None,
        )
        if baseline is None:
            return False
        return baseline.significantly_differs_from(self.stats[-1])

    def summary(self) -> str:
        bp = self.breaking_point()
        bp_text = f"{bp:.2f}" if bp is not None else "none"
        flag = "" if self.is_significant() else " (not significant)"
        return (
            f"{self.policy_name} / {self.perturbation_name}: "
            f"retention {self.retention:.1%}, "
            f"area {self.robustness_area:.3f}, "
            f"breaks at {bp_text}{flag}"
        )


def rank_by_brittleness(
    curves: list[DegradationCurve],
) -> list[DegradationCurve]:
    """Order curves worst-first by robustness area.

    Curves whose degradation is not statistically significant sort last
    regardless of area, so the top of the list is always something a reader can
    act on rather than noise with a bad point estimate.
    """
    return sorted(
        curves,
        key=lambda c: (not c.is_significant(), c.robustness_area),
    )


def compare_policies(
    curves: list[DegradationCurve], perturbation_name: str
) -> dict[str, float]:
    """Robustness area per policy on one axis, best first."""
    selected = {
        c.policy_name: c.robustness_area
        for c in curves
        if c.perturbation_name == perturbation_name
    }
    return dict(
        sorted(selected.items(), key=lambda kv: kv[1], reverse=True)
    )
