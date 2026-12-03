"""Policies that need no learned weights.

Two of them matter for the headline result:

``scripted``
    The classical comparison. A hand-written controller that ignores the camera
    entirely and drives toward the goal from proprioceptive state. It is the
    honest floor a learned policy has to beat, and it is the thing that does not
    degrade when the lighting changes.

``replay``
    Replays a recorded action sequence. Gives an upper bound on what the
    environment permits, and isolates environment stochasticity from policy
    error when a success rate comes out lower than expected.
"""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import NDArray

from vla_harness.core import Action, Observation
from vla_harness.policies.base import Policy
from vla_harness.policies.registry import register_policy


@register_policy("scripted")
class ScriptedPolicy(Policy):
    """A proportional controller over proprioceptive state.

    Deliberately blind to the camera. That is the point: when the perturbation
    suite dims the lights or adds dust, this policy's success rate is flat while
    a vision-conditioned one falls off. The size of that gap is the result.
    """

    name = "scripted"

    def __init__(
        self,
        goal: NDArray[np.float32] | None = None,
        gain: float = 0.5,
        action_dim: int = 7,
        max_action: float = 1.0,
        **kwargs: object,
    ):
        """
        Args:
            goal: Target state. When None the policy holds position, which makes
                it a useful null baseline for checking that the success metric
                is not trivially satisfiable.
            gain: Proportional gain on the state error.
            action_dim: Width of the action space.
            max_action: Symmetric clip applied to every dimension.
        """
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.goal = None if goal is None else np.asarray(goal, dtype=np.float32)
        self.gain = float(gain)
        self.action_dim = int(action_dim)
        self.max_action = float(max_action)

    def predict(self, observation: Observation) -> Action:
        if observation.state is None or self.goal is None:
            return np.zeros(self.action_dim, dtype=np.float32)

        state = observation.state[: len(self.goal)]
        error = self.goal - state
        action = np.zeros(self.action_dim, dtype=np.float32)
        width = min(len(error), self.action_dim)
        action[:width] = self.gain * error[:width]
        return np.clip(action, -self.max_action, self.max_action)


@register_policy("replay")
class ReplayPolicy(Policy):
    """Replays a fixed action sequence, holding the last action when it runs out."""

    name = "replay"

    def __init__(self, actions: NDArray[np.float32], **kwargs: object):
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.actions = np.asarray(actions, dtype=np.float32)
        if self.actions.ndim != 2:
            raise ValueError(
                f"replay actions must be 2-D (T, action_dim), got ndim "
                f"{self.actions.ndim}"
            )
        self._index = 0

    def reset(self) -> None:
        super().reset()
        self._index = 0

    def predict(self, observation: Observation) -> Action:
        index = min(self._index, len(self.actions) - 1)
        self._index += 1
        return cast(Action, self.actions[index])


@register_policy("random")
class RandomPolicy(Policy):
    """Uniform random actions from a seeded generator.

    Present so that every success-rate table has a chance-level row. A learned
    policy that does not clear this on a task is not working, however good its
    loss curve looked.
    """

    name = "random"

    def __init__(
        self,
        action_dim: int = 7,
        scale: float = 1.0,
        seed: int = 0,
        **kwargs: object,
    ):
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.action_dim = int(action_dim)
        self.scale = float(scale)
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)

    def reset(self) -> None:
        super().reset()
        self._rng = np.random.default_rng(self._seed)

    def predict(self, observation: Observation) -> Action:
        return self._rng.uniform(
            -self.scale, self.scale, size=self.action_dim
        ).astype(np.float32)
