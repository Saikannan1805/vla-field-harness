"""Environment interface, plus a synthetic environment the harness ships with.

The interface is deliberately small so that LIBERO, SimplerEnv or a Gymnasium
task can be wrapped in a few lines.

:class:`ReachEnv` exists so the repository runs end to end with no simulator, no
GPU and no checkpoint. It renders an actual image containing a coloured goal
marker, which means the visual perturbations genuinely destroy information a
vision-conditioned policy needs. Occlude the marker and a policy that reads the
goal from pixels fails, while the proprioceptive baseline does not. The
degradation curves it produces are therefore real measurements of a real
mechanism, not a mock-up, and they validate the harness before a single GPU
hour is spent.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from vla_harness.core import Image, Observation


class Environment(ABC):
    """Minimal environment contract used by the rollout loop."""

    #: Task identifier used in result paths and report grouping.
    task: str = "unnamed"

    #: Hard cap on episode length.
    max_steps: int = 100

    @abstractmethod
    def reset(self, seed: int) -> Observation:
        """Start a new episode deterministically from ``seed``."""

    @abstractmethod
    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[Observation, float, bool, dict[str, Any]]:
        """Advance one step.

        Returns:
            Next observation, reward, done flag, and an info dict. Info may set
            ``success`` and ``unsafe``, which the runner reads to decide the
            episode outcome.
        """

    @property
    @abstractmethod
    def action_dim(self) -> int:
        """Width of the action space."""

    def close(self) -> None:
        """Release resources.

        Optional, not abstract: most environments hold nothing that needs
        releasing, and forcing every subclass to write an empty method is
        noise.
        """
        return None


class ReachEnv(Environment):
    """A 2-D reaching task rendered to an image.

    An agent marker must reach a goal marker. The goal position is encoded only
    in the rendered pixels, never in the proprioceptive state, so a policy that
    reads the image can solve it and a policy that does not cannot. That
    asymmetry is what makes the visual perturbation axes bite.

    The instruction names the goal colour, so language perturbations bite too:
    corrupt the word "red" badly enough and a language-conditioned policy loses
    which marker to head for.
    """

    task = "reach"

    #: Goal colours and their RGB values. The instruction names one of these.
    COLORS: dict[str, tuple[int, int, int]] = {
        "red": (220, 40, 40),
        "blue": (40, 80, 220),
        "green": (40, 190, 80),
    }

    def __init__(
        self,
        image_size: int = 96,
        max_steps: int = 60,
        tolerance: float = 0.08,
        step_scale: float = 0.08,
        n_distractors: int = 2,
    ):
        """
        Args:
            image_size: Rendered frame is ``image_size`` square.
            max_steps: Episode cap.
            tolerance: Distance at which the goal counts as reached.
            step_scale: How far a unit action moves the agent.
            n_distractors: Non-goal markers in other colours. Forces the policy
                to use the instruction rather than heading for any marker.
        """
        self.image_size = int(image_size)
        self.max_steps = int(max_steps)
        self.tolerance = float(tolerance)
        self.step_scale = float(step_scale)
        self.n_distractors = int(n_distractors)

        self._rng = np.random.default_rng(0)
        self._agent: NDArray[np.float32] = np.zeros(2, dtype=np.float32)
        self._goal: NDArray[np.float32] = np.zeros(2, dtype=np.float32)
        self._goal_color = "red"
        self._distractors: list[tuple[NDArray[np.float32], str]] = []
        self._step_count = 0

    @property
    def action_dim(self) -> int:
        return 2

    def reset(self, seed: int) -> Observation:
        self._rng = np.random.default_rng(seed)
        self._step_count = 0

        colors = list(self.COLORS)
        self._goal_color = colors[int(self._rng.integers(0, len(colors)))]
        others = [c for c in colors if c != self._goal_color]

        # Keep markers away from the border so perturbations such as camera
        # shift do not push them out of frame, which would confound the axes.
        def sample() -> NDArray[np.float32]:
            return self._rng.uniform(0.15, 0.85, size=2).astype(np.float32)

        self._agent = sample()
        self._goal = sample()
        while np.linalg.norm(self._goal - self._agent) < 0.3:
            self._goal = sample()

        self._distractors = [
            (sample(), others[i % len(others)])
            for i in range(self.n_distractors)
        ]
        return self._observe()

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)[:2]
        action = np.clip(action, -1.0, 1.0)
        self._agent = np.clip(
            self._agent + action * self.step_scale, 0.05, 0.95
        ).astype(np.float32)
        self._step_count += 1

        distance = float(np.linalg.norm(self._goal - self._agent))
        success = distance < self.tolerance
        done = success or self._step_count >= self.max_steps
        reward = -distance + (1.0 if success else 0.0)

        info = {"success": success, "distance": distance, "unsafe": False}
        return self._observe(), reward, done, info

    def _observe(self) -> Observation:
        return Observation(
            images={"primary": self._render()},
            instruction=f"move to the {self._goal_color} marker",
            # Proprioception carries the agent position only. The goal is in
            # the pixels, which is the whole point of the task.
            state=self._agent.copy(),
            step=self._step_count,
        )

    def _render(self) -> Image:
        """Draw the scene: textured background, distractors, goal, agent."""
        size = self.image_size
        canvas = np.full((size, size, 3), 120, dtype=np.uint8)

        # Faint gradient so that brightness and contrast perturbations have
        # something to act on besides flat fill.
        ramp = np.linspace(-18, 18, size, dtype=np.float32)
        canvas = np.clip(
            canvas.astype(np.float32) + ramp[None, :, None], 0, 255
        ).astype(np.uint8)

        for position, color in self._distractors:
            self._draw_marker(canvas, position, self.COLORS[color], radius=4)
        self._draw_marker(
            canvas, self._goal, self.COLORS[self._goal_color], radius=6
        )
        self._draw_marker(canvas, self._agent, (250, 250, 250), radius=4)
        return cast(Image, canvas)

    def _draw_marker(
        self,
        canvas: Image,
        position: NDArray[np.float32],
        color: tuple[int, int, int],
        radius: int,
    ) -> None:
        """Draw a filled square marker at a normalized position."""
        size = self.image_size
        cx = int(position[0] * size)
        cy = int(position[1] * size)
        y0, y1 = max(0, cy - radius), min(size, cy + radius + 1)
        x0, x1 = max(0, cx - radius), min(size, cx + radius + 1)
        canvas[y0:y1, x0:x1] = color

    def goal_state(self) -> NDArray[np.float32]:
        """Ground-truth goal position.

        Used only to configure the proprioceptive oracle baseline. A policy
        under evaluation never sees this.
        """
        return cast(NDArray[np.float32], self._goal.copy())
