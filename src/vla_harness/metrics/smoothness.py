"""Action smoothness, including the discontinuity at chunk boundaries.

Two reasons this matters beyond aesthetics.

First, jagged actions are hard on hardware. Autoregressive VLAs that discretize
each dimension into bins produce quantized, stepped motion, and on a real
chassis that becomes vibration and wear.

Second, and more interesting for chunking models: when a policy commits to a
block of future actions and then replans, the first action of the new chunk can
jump away from the last action of the old one. The robot executed a plan made
for a world that has since moved. Measuring the size of that jump separates
"the model is wrong" from "the model is stale", and those have different fixes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from vla_harness.core import Trajectory


@dataclass(frozen=True, slots=True)
class SmoothnessStats:
    """Motion quality over an episode set."""

    mean_step_delta: float
    """Average L2 distance between consecutive actions."""

    mean_jerk: float
    """Average L2 norm of the second difference. Picks up stepped motion."""

    saturation_rate: float
    """Fraction of action components sitting at the limits of the space."""

    chunk_discontinuity: float | None
    """Mean action jump across replan boundaries, or None when not chunking."""

    discontinuity_ratio: float | None
    """Boundary jump divided by the within-chunk jump.

    The number to read. At 1.0 replanning is seamless. Much above 1.0 means the
    policy is making visibly different decisions once it sees a fresh
    observation, which is the signature of a chunk that outlived its scene.
    """

    def summary(self) -> str:
        parts = [
            f"step delta {self.mean_step_delta:.4f}",
            f"jerk {self.mean_jerk:.4f}",
            f"saturation {self.saturation_rate:.1%}",
        ]
        if self.discontinuity_ratio is not None:
            parts.append(f"chunk seam {self.discontinuity_ratio:.2f}x")
        return ", ".join(parts)


def _step_deltas(actions: NDArray[np.float32]) -> NDArray[np.float64]:
    """L2 norm of the first difference along time."""
    if len(actions) < 2:
        return np.zeros(0, dtype=np.float64)
    return cast(NDArray[np.float64], np.linalg.norm(np.diff(actions, axis=0), axis=1).astype(np.float64))


def compute_smoothness(
    trajectories: list[Trajectory],
    replan_every: int | None = None,
    action_limit: float = 1.0,
    saturation_tol: float = 1e-3,
) -> SmoothnessStats:
    """Aggregate motion-quality metrics across episodes.

    Args:
        trajectories: Episodes to analyze.
        replan_every: Control steps between forward passes. When given, the
            discontinuity metrics are computed at those boundaries.
        action_limit: Magnitude at which an action counts as saturated.
        saturation_tol: Tolerance on the saturation comparison.
    """
    all_deltas: list[NDArray[np.float64]] = []
    all_jerks: list[NDArray[np.float64]] = []
    boundary_deltas: list[float] = []
    interior_deltas: list[float] = []
    saturated = 0
    total_components = 0

    for traj in trajectories:
        actions = traj.action_array()
        if actions.size == 0:
            continue

        saturated += int(
            np.sum(np.abs(np.abs(actions) - action_limit) < saturation_tol)
        )
        total_components += actions.size

        deltas = _step_deltas(actions)
        if deltas.size:
            all_deltas.append(deltas)
        if len(actions) >= 3:
            all_jerks.append(
                np.linalg.norm(np.diff(actions, n=2, axis=0), axis=1).astype(
                    np.float64
                )
            )

        if replan_every and replan_every > 0 and deltas.size:
            # deltas[i] is the transition from step i to step i+1, so a replan
            # that happens at step k shows up at index k-1.
            indices = np.arange(len(deltas))
            is_boundary = ((indices + 1) % replan_every) == 0
            boundary_deltas.extend(deltas[is_boundary].tolist())
            interior_deltas.extend(deltas[~is_boundary].tolist())

    deltas_flat = np.concatenate(all_deltas) if all_deltas else np.zeros(0)
    jerks_flat = np.concatenate(all_jerks) if all_jerks else np.zeros(0)

    discontinuity: float | None = None
    ratio: float | None = None
    if boundary_deltas and interior_deltas:
        discontinuity = float(np.mean(boundary_deltas))
        interior_mean = float(np.mean(interior_deltas))
        ratio = discontinuity / interior_mean if interior_mean > 1e-9 else None

    return SmoothnessStats(
        mean_step_delta=float(deltas_flat.mean()) if deltas_flat.size else 0.0,
        mean_jerk=float(jerks_flat.mean()) if jerks_flat.size else 0.0,
        saturation_rate=(
            saturated / total_components if total_components else 0.0
        ),
        chunk_discontinuity=discontinuity,
        discontinuity_ratio=ratio,
    )
