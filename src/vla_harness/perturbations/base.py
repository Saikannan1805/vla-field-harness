"""The perturbation interface.

A perturbation takes a clean observation and returns a degraded one. Every
perturbation is graded by a ``severity`` in ``[0, 1]``, where 0 must be an exact
identity. That contract is what makes the degradation curve meaningful: the
point at severity 0 is the same episode the baseline ran, so any drop in the
curve is caused by the perturbation and not by a different rollout.

Perturbations are seeded per episode. Two runs of the harness apply pixel-wise
identical corruption, which is what lets you diff two checkpoints and attribute
the difference to the model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from vla_harness.core import Observation


class Perturbation(ABC):
    """Base class for observation corruptions.

    Subclasses implement :meth:`apply`. The identity guarantee at severity 0 is
    enforced in :meth:`__call__`, so subclasses may assume ``severity > 0``.
    """

    #: Name used in configs, result paths and report axes.
    name: str = "unnamed"

    #: Short description of what real-world condition this stands in for.
    #: Surfaced in the report so a reader knows why the axis exists.
    rationale: str = ""

    def __init__(self, **params: Any):
        self.params = params

    @abstractmethod
    def apply(
        self, observation: Observation, severity: float, rng: np.random.Generator
    ) -> Observation:
        """Return a corrupted copy of ``observation``.

        Args:
            observation: The clean observation.
            severity: Strictly positive, at most 1.0.
            rng: Episode-seeded generator. Use it for every random draw so that
                corruption is reproducible.
        """

    def __call__(
        self, observation: Observation, severity: float, rng: np.random.Generator
    ) -> Observation:
        """Apply the perturbation, short-circuiting the identity case.

        Raises:
            ValueError: If severity falls outside ``[0, 1]``.
        """
        if not 0.0 <= severity <= 1.0:
            raise ValueError(
                f"{self.name}: severity must be in [0, 1], got {severity}"
            )
        if severity == 0.0:
            return observation
        return self.apply(observation, severity, rng)

    def describe(self) -> dict[str, Any]:
        """Metadata recorded with results."""
        return {
            "name": self.name,
            "class": type(self).__name__,
            "rationale": self.rationale,
            "params": self.params,
        }


class Identity(Perturbation):
    """The clean baseline. Always returns the observation unchanged."""

    name = "clean"
    rationale = "Unperturbed baseline. Every degradation curve starts here."

    def apply(
        self, observation: Observation, severity: float, rng: np.random.Generator
    ) -> Observation:
        return observation


class Compose(Perturbation):
    """Apply several perturbations in sequence at a shared severity.

    Useful for the realistic case. A solar site at the end of the day is dim
    *and* dusty *and* the robot is vibrating. Single-axis curves tell you where
    a model is brittle; a composed condition tells you whether it survives a
    real afternoon.
    """

    name = "composed"

    def __init__(self, perturbations: list[Perturbation], **params: Any):
        super().__init__(**params)
        if not perturbations:
            raise ValueError("Compose needs at least one perturbation")
        self.perturbations = perturbations
        self.name = "+".join(p.name for p in perturbations)
        self.rationale = "Combined field conditions: " + "; ".join(
            p.rationale for p in perturbations if p.rationale
        )

    def apply(
        self, observation: Observation, severity: float, rng: np.random.Generator
    ) -> Observation:
        for perturbation in self.perturbations:
            observation = perturbation(observation, severity, rng)
        return observation

    def describe(self) -> dict[str, Any]:
        meta = super().describe()
        meta["components"] = [p.describe() for p in self.perturbations]
        return meta


_REGISTRY: dict[str, type[Perturbation]] = {}


def register_perturbation(cls: type[Perturbation]) -> type[Perturbation]:
    """Class decorator registering a perturbation under its ``name``."""
    key = cls.name.lower()
    if key in _REGISTRY:
        raise ValueError(f"Perturbation '{cls.name}' is already registered")
    _REGISTRY[key] = cls
    return cls


def build_perturbation(name: str, **kwargs: Any) -> Perturbation:
    """Instantiate a registered perturbation by name.

    Raises:
        KeyError: If the name is not registered.
    """
    key = name.lower()
    if key not in _REGISTRY:
        raise KeyError(
            f"Unknown perturbation '{name}'. Registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[key](**kwargs)


def available_perturbations() -> list[str]:
    """All registered perturbation names."""
    return sorted(_REGISTRY)


register_perturbation(Identity)
