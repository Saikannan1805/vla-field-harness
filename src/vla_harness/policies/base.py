"""The policy interface every model adapter implements.

A VLA checkpoint, a scripted controller and a classical planner all look the
same to the evaluation runner. That is what makes a learned policy comparable
against a classical approach on identical episodes and identical seeds.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

import numpy as np

from vla_harness.core import Action, Observation, PolicyOutput


class Policy(ABC):
    """Base class for anything that maps observations to actions.

    Subclasses implement :meth:`predict`. Latency measurement, chunk caching and
    reset bookkeeping are handled here so that every adapter reports timings the
    same way and the numbers stay comparable across models.
    """

    #: Human readable name used in reports and on-disk paths.
    name: str = "unnamed"

    #: Control frequency the policy is intended to run at, in Hz. Used to flag
    #: policies whose measured latency cannot sustain their own control loop.
    target_hz: float | None = None

    def __init__(self, name: str | None = None, target_hz: float | None = None):
        if name is not None:
            self.name = name
        if target_hz is not None:
            self.target_hz = target_hz
        self._chunk: Action | None = None
        self._chunk_index: int = 0

    @abstractmethod
    def predict(self, observation: Observation) -> Action:
        """Return an action or an action chunk for one observation.

        Implementations should do no timing of their own. Return either shape
        ``(action_dim,)`` for single-step policies or ``(horizon, action_dim)``
        for chunking policies such as flow matching and diffusion models.
        """

    def reset(self) -> None:
        """Clear any episode-local state.

        Called by the runner before every episode. Subclasses that hold hidden
        state or a history buffer must extend this and call ``super().reset()``.
        """
        self._chunk = None
        self._chunk_index = 0

    def act(self, observation: Observation) -> PolicyOutput:
        """Run :meth:`predict` with latency measurement.

        This is what the runner calls. The perf counter wraps only the forward
        pass, so the reported latency is the number that decides whether a model
        can keep up with a real control loop.
        """
        start = time.perf_counter()
        actions = self.predict(observation)
        latency_ms = (time.perf_counter() - start) * 1000.0

        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim not in (1, 2):
            raise ValueError(
                f"{self.name}: expected action of ndim 1 or 2, got {actions.ndim}"
            )
        return PolicyOutput(actions=actions, latency_ms=latency_ms)

    def sustainable_hz(self, median_latency_ms: float) -> float:
        """Control frequency this policy can sustain at a given latency.

        A chunking policy amortizes one forward pass over ``horizon`` steps, so
        its effective rate is higher than ``1000 / latency``. Subclasses that
        chunk should override :attr:`chunk_horizon`.
        """
        if median_latency_ms <= 0:
            return float("inf")
        return (1000.0 / median_latency_ms) * self.chunk_horizon

    @property
    def chunk_horizon(self) -> int:
        """Actions produced per forward pass. One unless the policy chunks."""
        return 1

    @contextmanager
    def episode(self) -> Iterator[None]:
        """Scope an episode so state is cleared even when a rollout raises."""
        self.reset()
        try:
            yield
        finally:
            self.reset()

    def describe(self) -> dict[str, Any]:
        """Metadata recorded alongside results for reproducibility."""
        return {
            "name": self.name,
            "class": type(self).__name__,
            "chunk_horizon": self.chunk_horizon,
            "target_hz": self.target_hz,
        }


class ChunkingPolicy(Policy):
    """A policy that predicts several future actions per forward pass.

    Wraps a chunk-producing model so the runner can still step one action at a
    time. The model is queried once every ``horizon`` steps and the cached chunk
    is consumed in between, which is how these models are deployed in practice
    and what makes their effective control rate higher than raw latency implies.
    """

    def __init__(
        self,
        horizon: int,
        name: str | None = None,
        target_hz: float | None = None,
        replan_every: int | None = None,
    ):
        """
        Args:
            horizon: Number of future actions the model emits per call.
            replan_every: Steps consumed before querying the model again.
                Defaults to ``horizon``, meaning the whole chunk is executed.
                Setting it lower trades compute for responsiveness, which is the
                knob that matters when the scene changes mid-chunk.
        """
        super().__init__(name=name, target_hz=target_hz)
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        self._horizon = horizon
        self._replan_every = replan_every if replan_every is not None else horizon
        if not 1 <= self._replan_every <= horizon:
            raise ValueError(
                f"replan_every must be in [1, {horizon}], got {self._replan_every}"
            )

    @property
    def chunk_horizon(self) -> int:
        return self._replan_every

    @abstractmethod
    def predict_chunk(self, observation: Observation) -> Action:
        """Return a chunk of shape ``(horizon, action_dim)``."""

    def predict(self, observation: Observation) -> Action:
        """Serve the next action, querying the model only when the chunk runs out."""
        if self._chunk is None or self._chunk_index >= self._replan_every:
            chunk = np.asarray(self.predict_chunk(observation), dtype=np.float32)
            if chunk.ndim != 2:
                raise ValueError(
                    f"{self.name}: predict_chunk must return 2-D actions, "
                    f"got ndim {chunk.ndim}"
                )
            self._chunk = chunk
            self._chunk_index = 0

        action = self._chunk[min(self._chunk_index, len(self._chunk) - 1)]
        self._chunk_index += 1
        return cast(Action, action)

    def act(self, observation: Observation) -> PolicyOutput:
        """Report zero latency on steps served from the cached chunk.

        Only the steps that actually trigger a forward pass carry a latency
        reading. Averaging zeros into the distribution would understate the real
        cost, so the metrics layer filters them out rather than this one.
        """
        needs_forward = self._chunk is None or self._chunk_index >= self._replan_every
        output = super().act(observation)
        if not needs_forward:
            return PolicyOutput(
                actions=output.actions,
                latency_ms=0.0,
                info={"cached": True},
            )
        return PolicyOutput(
            actions=output.actions,
            latency_ms=output.latency_ms,
            info={"cached": False},
        )

    def describe(self) -> dict[str, Any]:
        meta = super().describe()
        meta.update(
            {"horizon": self._horizon, "replan_every": self._replan_every}
        )
        return meta
