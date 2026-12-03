"""Measure how vision-language-action policies degrade under field conditions.

A VLA that scores well on a clean benchmark can still be unusable outdoors. The
light changes, dust kicks up, the camera gets knocked, and the operator phrases
the task differently than the annotator did. This package measures what happens
then, and reports it with the uncertainty that goes with the sample size.
"""

__version__ = "0.1.0"

from vla_harness.core import (
    EvalCondition,
    FailureMode,
    Observation,
    PolicyOutput,
    Trajectory,
)

__all__ = [
    "EvalCondition",
    "FailureMode",
    "Observation",
    "PolicyOutput",
    "Trajectory",
    "__version__",
]
