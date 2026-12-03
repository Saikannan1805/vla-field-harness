"""Core data types shared across the harness.

Everything that crosses a module boundary is defined here so that policies,
perturbations, metrics and analysis stay decoupled from each other.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
"""An RGB image with shape (H, W, 3) and values in [0, 255]."""

Action = NDArray[np.float32]
"""A single action vector, or an action chunk with shape (horizon, action_dim)."""


@dataclass(frozen=True, slots=True)
class Observation:
    """One timestep of sensory input handed to a policy.

    Attributes:
        images: Camera frames keyed by camera name, for example "wrist" or
            "overhead". VLA policies are usually trained on a fixed camera set,
            so the adapter is responsible for selecting and ordering them.
        instruction: The natural language task instruction.
        state: Proprioceptive state such as joint angles or gripper width.
            None when the policy does not consume proprioception.
        step: Zero-based timestep index inside the episode.
    """

    images: dict[str, Image]
    instruction: str
    state: NDArray[np.float32] | None = None
    step: int = 0

    def primary_image(self) -> Image:
        """Return the first camera frame in insertion order.

        Raises:
            ValueError: If the observation carries no images.
        """
        if not self.images:
            raise ValueError("Observation has no camera frames")
        return next(iter(self.images.values()))


@dataclass(frozen=True, slots=True)
class PolicyOutput:
    """What a policy returns for one observation.

    Attributes:
        actions: Either a single action of shape (action_dim,) or a chunk of
            shape (horizon, action_dim). Chunking policies such as the pi0
            family return many future actions at once, so the runner has to
            handle both shapes.
        latency_ms: Wall clock time spent inside the policy forward pass.
            Measured by the adapter, not by the runner, so that batching and
            device transfer costs are attributed correctly.
        info: Optional diagnostics such as token logprobs or denoising steps.
    """

    actions: Action
    latency_ms: float
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def is_chunked(self) -> bool:
        """True when the policy returned more than one future action."""
        return self.actions.ndim == 2

    @property
    def horizon(self) -> int:
        """Number of actions returned. One for non-chunking policies."""
        return int(self.actions.shape[0]) if self.is_chunked else 1


class FailureMode(str, Enum):
    """Why an episode ended without success.

    The taxonomy is deliberately small. Each mode has to be decidable from the
    recorded trajectory alone, without a human watching the video, otherwise it
    cannot be computed over a few thousand rollouts.
    """

    SUCCESS = "success"
    TIMEOUT = "timeout"
    """Ran out of steps while still making progress."""

    STALLED = "stalled"
    """Action magnitude collapsed near zero for a sustained window."""

    REPETITIVE = "repetitive"
    """Policy locked into a short repeating action cycle."""

    DIVERGENT = "divergent"
    """Actions saturated at the limits of the action space."""

    UNSAFE = "unsafe"
    """Environment reported a collision or constraint violation."""

    ENV_ERROR = "env_error"
    """Simulator or adapter raised. Excluded from success rate denominators."""


@dataclass(slots=True)
class Trajectory:
    """A complete episode rollout.

    Stored per episode so that a run can be resumed, re-analyzed with a new
    failure taxonomy, or re-rendered without re-running the policy.
    """

    episode_id: str
    task: str
    instruction: str
    policy_name: str
    perturbation_name: str
    severity: float
    seed: int
    actions: list[Action] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    latencies_ms: list[float] = field(default_factory=list)
    success: bool = False
    failure_mode: FailureMode = FailureMode.TIMEOUT
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        """Number of environment steps taken."""
        return len(self.actions)

    def action_array(self) -> NDArray[np.float32]:
        """Stack actions into shape (T, action_dim).

        Returns an empty 2-D array when the episode recorded no steps, so that
        downstream metrics can rely on ``ndim == 2`` without branching.
        """
        if not self.actions:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack(self.actions).astype(np.float32)


@dataclass(frozen=True, slots=True)
class EvalCondition:
    """One cell of the evaluation grid: a policy under one perturbation.

    Severity 0.0 is the clean baseline. The same condition is replayed across
    many seeds, and the seeds are derived from the condition so that two runs
    of the harness evaluate identical episodes.
    """

    policy_name: str
    task: str
    perturbation_name: str
    severity: float

    @property
    def key(self) -> str:
        """Stable identifier used for on-disk layout and report grouping."""
        return (
            f"{self.policy_name}/{self.task}/"
            f"{self.perturbation_name}@{self.severity:.2f}"
        )

    @property
    def is_baseline(self) -> bool:
        """True for the unperturbed condition."""
        return self.severity == 0.0
