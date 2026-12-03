"""A vision and language conditioned reference policy.

This is **not** a VLA and no result from it says anything about OpenVLA, SmolVLA
or any other model. It is a reference implementation with the same *information
dependency* as a VLA: it reads the camera to find where to go and reads the
instruction to decide which target counts. Nothing else about it is comparable.

It exists for three reasons:

1. It makes the repository runnable with no GPU, no checkpoint and no
   simulator, so the harness can be validated before any compute is spent.
2. It proves the perturbation axes bite. Occlude the goal marker and this
   policy fails, because the information it needs is genuinely gone. A
   perturbation suite that leaves a pixel-reading policy untouched is not
   testing anything.
3. It gives the degradation plots a known-good shape to compare against. When a
   real checkpoint degrades differently, that difference is about the model.

The honest limitation: colour thresholding has no semantics. It degrades under
occlusion and glare for the same reason a VLA does, and under paraphrase for a
much shallower reason, since it only needs the colour word to survive. Treat
its language curve as a lower bound on difficulty, not as a prediction.
"""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import NDArray

from vla_harness.core import Action, Observation
from vla_harness.policies.base import Policy
from vla_harness.policies.registry import register_policy


@register_policy("color_tracker")
class ColorTrackerPolicy(Policy):
    """Steer toward the image region matching the colour named in the instruction."""

    name = "color_tracker"

    #: Reference colours, matching ``ReachEnv.COLORS``.
    TARGETS: dict[str, tuple[int, int, int]] = {
        "red": (220, 40, 40),
        "blue": (40, 80, 220),
        "green": (40, 190, 80),
    }

    #: Words that identify a colour even after mild corruption. Prefix matching
    #: on three characters survives a dropped or transposed final letter, which
    #: is what the typo perturbation produces most often.
    _PREFIX_LEN = 3

    def __init__(
        self,
        gain: float = 6.0,
        match_threshold: float = 90.0,
        agent_color: tuple[int, int, int] = (250, 250, 250),
        **kwargs: object,
    ):
        """
        Args:
            gain: Proportional gain on the image-space error.
            match_threshold: Max RGB distance for a pixel to count as the
                target colour. Loose enough to survive mild haze, tight enough
                that heavy dust genuinely breaks the match, which is the
                behaviour that makes the dust axis informative.
            agent_color: Colour of the agent marker, located the same way.
        """
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.gain = float(gain)
        self.match_threshold = float(match_threshold)
        self.agent_color = agent_color
        self._last_action: NDArray[np.float32] = np.zeros(2, dtype=np.float32)

    def reset(self) -> None:
        super().reset()
        self._last_action = np.zeros(2, dtype=np.float32)

    def _parse_target(self, instruction: str) -> tuple[int, int, int] | None:
        """Find the colour named in the instruction.

        Falls back to prefix matching so that a corrupted word such as "redd" or
        "rd" still resolves. Returns None when no colour is recoverable, which
        is a real failure and is reported as a stall rather than hidden behind a
        default guess.
        """
        words = [w.lower().strip(".,!?;:") for w in instruction.split()]
        for word in words:
            if word in self.TARGETS:
                return self.TARGETS[word]
        for word in words:
            if len(word) < self._PREFIX_LEN:
                continue
            for name, rgb in self.TARGETS.items():
                if word[: self._PREFIX_LEN] == name[: self._PREFIX_LEN]:
                    return rgb
        return None

    def _locate(
        self, image: NDArray[np.uint8], color: tuple[int, int, int]
    ) -> NDArray[np.float32] | None:
        """Centroid of pixels near ``color``, in normalized image coordinates.

        Returns None when too few pixels match, which is exactly what occlusion,
        heavy dust and strong glare cause.
        """
        diff = image.astype(np.float32) - np.array(color, dtype=np.float32)
        distance = np.linalg.norm(diff, axis=2)
        mask = distance < self.match_threshold
        if mask.sum() < 4:
            return None
        ys, xs = np.nonzero(mask)
        h, w = image.shape[:2]
        return np.array([xs.mean() / w, ys.mean() / h], dtype=np.float32)

    def predict(self, observation: Observation) -> Action:
        target_color = self._parse_target(observation.instruction)
        if target_color is None:
            # No recoverable colour word. Hold position rather than guess, so
            # the failure classifier records a stall and the language axis gets
            # an honest reading.
            return np.zeros(2, dtype=np.float32)

        image = observation.primary_image()
        goal = self._locate(image, target_color)
        agent = self._locate(image, self.agent_color)

        if goal is None:
            # Target not visible. Repeat the last command briefly, which is what
            # a real controller does on a dropped detection, and let the stall
            # rule catch it if the target never comes back.
            self._last_action = (self._last_action * 0.5).astype(np.float32)
            return cast(Action, self._last_action.copy())

        if agent is None and observation.state is not None:
            agent = observation.state[:2].astype(np.float32)
        elif agent is None:
            return np.zeros(2, dtype=np.float32)

        action = np.clip(self.gain * (goal - agent), -1.0, 1.0).astype(np.float32)
        self._last_action = action
        return cast(Action, action)


@register_policy("oracle")
class OraclePolicy(Policy):
    """Drives straight to the true goal, ignoring the camera entirely.

    The ceiling of the result table and the control for the whole experiment.
    Its success rate is flat across every visual perturbation by construction,
    because it never looks at an image. When a vision-conditioned policy's curve
    falls while this one stays level, the drop is attributable to the
    perturbation rather than to the task getting harder.
    """

    name = "oracle"

    def __init__(self, gain: float = 6.0, **kwargs: object):
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.gain = float(gain)
        self._goal: NDArray[np.float32] | None = None

    def bind_goal(self, goal: NDArray[np.float32]) -> None:
        """Supply the ground-truth goal for the current episode.

        Called by the runner, which has environment access. Kept off the
        observation so no evaluated policy can reach it.
        """
        self._goal = np.asarray(goal, dtype=np.float32)

    def reset(self) -> None:
        super().reset()
        self._goal = None

    def predict(self, observation: Observation) -> Action:
        if self._goal is None or observation.state is None:
            return np.zeros(2, dtype=np.float32)
        error = self._goal - observation.state[:2]
        return cast(Action, np.clip(self.gain * error, -1.0, 1.0).astype(np.float32))
