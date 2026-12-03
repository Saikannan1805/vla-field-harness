"""Classify why an episode failed, from the trajectory alone.

Watching rollout videos does not scale past a few dozen episodes, and a grid of
policies by perturbations by severities by seeds runs into the thousands. Every
rule here is decidable from recorded actions and rewards, so the taxonomy can be
recomputed over a whole run in seconds and re-run after the rules change without
touching a GPU.

The modes are ordered by specificity. A policy can be both stalled and
repetitive; the classifier reports the more informative one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vla_harness.core import FailureMode, Trajectory


@dataclass(frozen=True, slots=True)
class ClassifierConfig:
    """Thresholds for the failure rules.

    Defaults are deliberately conservative. A rule that fires too readily turns
    the taxonomy into noise, and an unclassified timeout is more honest than a
    confident wrong label.
    """

    stall_window: int = 10
    """Consecutive steps of near-zero action that count as a stall."""

    stall_magnitude: float = 1e-2
    """Action norm below which a step counts as idle."""

    repeat_window: int = 20
    """Steps examined when looking for a repeating cycle."""

    repeat_max_period: int = 5
    """Longest cycle length tested."""

    repeat_tolerance: float = 1e-3
    """Max mean distance for two sub-sequences to count as a repeat."""

    saturation_rate: float = 0.8
    """Fraction of saturated components that counts as divergence."""

    action_limit: float = 1.0
    """Magnitude treated as the edge of the action space."""


DEFAULT_CONFIG = ClassifierConfig()


def _is_stalled(actions: np.ndarray, cfg: ClassifierConfig) -> bool:
    """True when the policy stopped commanding motion for a sustained window."""
    if len(actions) < cfg.stall_window:
        return False
    norms = np.linalg.norm(actions, axis=1)
    tail = norms[-cfg.stall_window :]
    return bool(np.all(tail < cfg.stall_magnitude))


def _is_repetitive(actions: np.ndarray, cfg: ClassifierConfig) -> bool:
    """True when the tail of the episode is a short repeating cycle.

    Checks each candidate period by comparing the final window against itself
    shifted by that period. This is the behavior the MultiNet benchmark saw in
    pi0 collapsing onto a few actions, and it looks nothing like a timeout even
    though both end with the task unfinished.
    """
    if len(actions) < cfg.repeat_window:
        return False
    window = actions[-cfg.repeat_window :]
    for period in range(1, cfg.repeat_max_period + 1):
        if period * 2 > len(window):
            break
        a = window[period:]
        b = window[:-period]
        if np.mean(np.linalg.norm(a - b, axis=1)) < cfg.repeat_tolerance:
            return True
    return False


def _is_divergent(actions: np.ndarray, cfg: ClassifierConfig) -> bool:
    """True when most action components are pinned at the limits."""
    if actions.size == 0:
        return False
    tail = actions[-min(len(actions), cfg.repeat_window) :]
    at_limit = np.abs(np.abs(tail) - cfg.action_limit) < 1e-3
    return bool(at_limit.mean() >= cfg.saturation_rate)


def classify(
    trajectory: Trajectory, cfg: ClassifierConfig = DEFAULT_CONFIG
) -> FailureMode:
    """Assign a failure mode to one episode.

    Successes and environment errors are passed through unchanged, since those
    are decided by the runner rather than inferred here.
    """
    if trajectory.success:
        return FailureMode.SUCCESS
    if trajectory.failure_mode in (FailureMode.ENV_ERROR, FailureMode.UNSAFE):
        return trajectory.failure_mode

    actions = trajectory.action_array()
    if actions.size == 0:
        return FailureMode.ENV_ERROR

    # Order matters. A stall is also a period-1 cycle, so the repetition rule
    # would claim it first and report the less informative label. Divergence is
    # checked before both because saturated actions can oscillate between the
    # limits, which reads as a cycle while the real problem is the saturation.
    if _is_divergent(actions, cfg):
        return FailureMode.DIVERGENT
    if _is_stalled(actions, cfg):
        return FailureMode.STALLED
    if _is_repetitive(actions, cfg):
        return FailureMode.REPETITIVE
    return FailureMode.TIMEOUT


def classify_all(
    trajectories: list[Trajectory], cfg: ClassifierConfig = DEFAULT_CONFIG
) -> list[Trajectory]:
    """Label a list of episodes in place and return it.

    Mutates ``failure_mode`` so that a run can be reclassified after the rules
    change without re-running any policy.
    """
    for trajectory in trajectories:
        trajectory.failure_mode = classify(trajectory, cfg)
    return trajectories


def failure_shift(
    baseline: list[Trajectory], perturbed: list[Trajectory]
) -> dict[str, tuple[float, float, float]]:
    """How the mix of failure modes changes under perturbation.

    A success rate that falls from 80 to 40 percent says the policy got worse.
    This says *how*. Shifting into ``stalled`` means the policy stopped acting,
    which points at the vision encoder losing the scene. Shifting into
    ``divergent`` means it acted confidently in the wrong direction, which
    points at the action head. Those need different fixes.

    Returns:
        Mode name to (baseline fraction, perturbed fraction, delta).
    """
    def fractions(trajectories: list[Trajectory]) -> dict[str, float]:
        usable = [
            t for t in trajectories if t.failure_mode != FailureMode.ENV_ERROR
        ]
        if not usable:
            return {}
        counts: dict[str, int] = {}
        for t in usable:
            counts[t.failure_mode.value] = counts.get(t.failure_mode.value, 0) + 1
        return {k: v / len(usable) for k, v in counts.items()}

    before = fractions(baseline)
    after = fractions(perturbed)
    modes = sorted(set(before) | set(after))
    return {
        mode: (before.get(mode, 0.0), after.get(mode, 0.0),
               after.get(mode, 0.0) - before.get(mode, 0.0))
        for mode in modes
    }
