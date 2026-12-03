"""Named collections of perturbations.

A suite is what you actually run. Single-axis suites locate brittleness;
composed suites answer whether the policy survives a real shift on site.
"""

from __future__ import annotations

from vla_harness.perturbations.base import Compose, Identity, Perturbation
from vla_harness.perturbations.language import (
    DistractorClause,
    Paraphrase,
    Terseness,
    Typos,
    Verbosity,
)
from vla_harness.perturbations.visual import (
    Brightness,
    CameraShift,
    Dust,
    Glare,
    MotionBlur,
    Occlusion,
    SensorNoise,
)

#: Default severity ladder. Includes 0.0 so the baseline is measured inside the
#: same loop as the perturbed conditions, on the same seeds.
DEFAULT_SEVERITIES: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


def visual_suite() -> list[Perturbation]:
    """Single-axis visual corruptions."""
    return [
        Brightness(direction="dark"),
        Brightness(direction="bright"),
        Glare(),
        Dust(),
        MotionBlur(),
        Occlusion(),
        CameraShift(),
        SensorNoise(),
    ]


def language_suite() -> list[Perturbation]:
    """Single-axis instruction corruptions."""
    return [
        Paraphrase(),
        Verbosity(),
        Terseness(),
        Typos(),
        DistractorClause(),
    ]


def field_conditions() -> list[Perturbation]:
    """Composed conditions that mirror real moments on a solar site.

    These are the headline numbers. A reader who sees only one table should see
    this one, because a single-axis curve overstates how robust a policy is:
    real degradation arrives on several axes at once.
    """
    dusk = Compose([Brightness(direction="dark"), SensorNoise()])
    dusk.name = "dusk"
    dusk.rationale = "End of day: falling light and sensor gain noise."

    midday = Compose([Brightness(direction="bright"), Glare()])
    midday.name = "midday_glare"
    midday.rationale = "Overhead sun with specular reflection off panel glass."

    windy = Compose([Dust(), MotionBlur()])
    windy.name = "windy_site"
    windy.rationale = "Airborne dust with chassis motion over graded ground."

    busy = Compose([Occlusion(), DistractorClause()])
    busy.name = "busy_site"
    busy.rationale = "Crew in frame while the operator narrates extra context."

    worst = Compose(
        [Brightness(direction="dark"), Dust(), MotionBlur(), CameraShift()]
    )
    worst.name = "worst_case"
    worst.rationale = "Several field conditions at once. The stress test."

    return [dusk, midday, windy, busy, worst]


def full_suite() -> list[Perturbation]:
    """Everything, baseline first."""
    return [Identity(), *visual_suite(), *language_suite(), *field_conditions()]


SUITES = {
    "visual": visual_suite,
    "language": language_suite,
    "field": field_conditions,
    "full": full_suite,
    "smoke": lambda: [Identity(), Brightness(direction="dark"), Paraphrase()],
}


def build_suite(name: str) -> list[Perturbation]:
    """Return a named suite, always with the clean baseline included.

    Raises:
        KeyError: If the suite name is not defined.
    """
    if name not in SUITES:
        raise KeyError(f"Unknown suite '{name}'. Available: {sorted(SUITES)}")
    perturbations = SUITES[name]()
    if not any(isinstance(p, Identity) for p in perturbations):
        perturbations = [Identity(), *perturbations]
    return perturbations
