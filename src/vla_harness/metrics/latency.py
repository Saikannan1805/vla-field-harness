"""Inference latency against the control rate a robot actually needs.

Success rate alone does not tell you whether a policy can be deployed. Fine
manipulation wants something in the range of 10 to 100 Hz, and a 7B
autoregressive model producing one action per forward pass is often an order of
magnitude short of that on hardware a robot can carry.

Chunking changes the arithmetic. A model that emits 50 future actions per call
amortizes one forward pass across many control steps, so its sustainable rate is
the raw rate multiplied by the replan interval. This module reports both, because
quoting only the raw number understates chunking models and quoting only the
amortized number hides that the robot is executing stale actions in between.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vla_harness.core import Trajectory


@dataclass(frozen=True, slots=True)
class LatencyStats:
    """Latency distribution and what control rate it supports."""

    n_forward_passes: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    chunk_horizon: int
    raw_hz: float
    """Control rate if every step needed a forward pass."""

    sustainable_hz: float
    """Control rate accounting for chunk amortization."""

    def meets(self, required_hz: float) -> bool:
        """Whether the policy sustains a required control rate.

        Judged on p95 rather than the median. A controller that misses its
        deadline one step in twenty is not running at that rate, and tail
        latency is what a median hides.
        """
        if self.p95_ms <= 0:
            return True
        return (1000.0 / self.p95_ms) * self.chunk_horizon >= required_hz

    def headroom(self, required_hz: float) -> float:
        """Ratio of sustainable rate to required rate. Below 1.0 fails."""
        if required_hz <= 0:
            return float("inf")
        return self.sustainable_hz / required_hz

    def summary(self) -> str:
        return (
            f"median {self.median_ms:.1f} ms, p95 {self.p95_ms:.1f} ms, "
            f"{self.sustainable_hz:.1f} Hz sustainable"
        )


def compute_latency(
    trajectories: list[Trajectory], chunk_horizon: int = 1
) -> LatencyStats:
    """Aggregate per-step latencies across episodes.

    Zero-latency steps are dropped before aggregating. A chunking policy records
    zero for steps served from its cache, and averaging those in would report a
    forward-pass cost several times lower than the real one.

    Args:
        trajectories: Episodes to aggregate over.
        chunk_horizon: Control steps covered per forward pass, from
            :attr:`Policy.chunk_horizon`.
    """
    samples = np.array(
        [lat for t in trajectories for lat in t.latencies_ms if lat > 0.0],
        dtype=np.float64,
    )
    if samples.size == 0:
        return LatencyStats(
            n_forward_passes=0,
            mean_ms=0.0,
            median_ms=0.0,
            p95_ms=0.0,
            p99_ms=0.0,
            max_ms=0.0,
            chunk_horizon=chunk_horizon,
            raw_hz=float("inf"),
            sustainable_hz=float("inf"),
        )

    median = float(np.median(samples))
    raw_hz = 1000.0 / median if median > 0 else float("inf")
    return LatencyStats(
        n_forward_passes=int(samples.size),
        mean_ms=float(samples.mean()),
        median_ms=median,
        p95_ms=float(np.percentile(samples, 95)),
        p99_ms=float(np.percentile(samples, 99)),
        max_ms=float(np.max(samples)),
        chunk_horizon=chunk_horizon,
        raw_hz=raw_hz,
        sustainable_hz=raw_hz * chunk_horizon,
    )


#: Control rates that different kinds of robot work need. Used by the report to
#: mark which deployment targets a measured policy can and cannot hit.
CONTROL_RATE_TARGETS: dict[str, float] = {
    "coarse_navigation": 5.0,
    "mobile_manipulation": 10.0,
    "dexterous_manipulation": 50.0,
    "contact_rich": 100.0,
}


def deployment_verdict(stats: LatencyStats) -> dict[str, bool]:
    """Which control-rate targets this latency profile can sustain."""
    return {
        name: stats.meets(hz) for name, hz in CONTROL_RATE_TARGETS.items()
    }
