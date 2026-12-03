"""Perturbation contract tests.

The whole harness rests on two properties. Severity 0 must be an exact
identity, or the baseline is not the same episode the perturbed runs saw.
And corruption must be reproducible from the seed, or two runs are not
comparable. Both are tested here for every registered perturbation rather than
for a hand-picked few, so a new one cannot be added without satisfying them.
"""

from __future__ import annotations

import numpy as np
import pytest

from vla_harness.core import Observation
from vla_harness.perturbations import (
    Brightness,
    Compose,
    Occlusion,
    Paraphrase,
    Typos,
    available_perturbations,
    build_perturbation,
    build_suite,
)


@pytest.fixture
def observation() -> Observation:
    rng = np.random.default_rng(0)
    return Observation(
        images={"primary": rng.integers(0, 255, (48, 48, 3), dtype=np.uint8)},
        instruction="move to the red marker",
        state=np.array([0.5, 0.5], dtype=np.float32),
    )


@pytest.mark.parametrize("name", available_perturbations())
def test_zero_severity_is_identity(name: str, observation: Observation) -> None:
    """Severity 0 must return the observation untouched, bit for bit."""
    perturbation = build_perturbation(name)
    result = perturbation(observation, 0.0, np.random.default_rng(1))
    assert result.instruction == observation.instruction
    for key, image in observation.images.items():
        np.testing.assert_array_equal(result.images[key], image)


@pytest.mark.parametrize("name", available_perturbations())
def test_same_seed_same_corruption(name: str, observation: Observation) -> None:
    """Two applications with the same seed must agree exactly."""
    perturbation = build_perturbation(name)
    a = perturbation(observation, 0.7, np.random.default_rng(42))
    b = perturbation(observation, 0.7, np.random.default_rng(42))
    assert a.instruction == b.instruction
    for key in observation.images:
        np.testing.assert_array_equal(a.images[key], b.images[key])


@pytest.mark.parametrize("name", available_perturbations())
def test_output_stays_valid(name: str, observation: Observation) -> None:
    """Images must remain uint8 and keep their shape. Instructions stay non-empty.

    A perturbation that returns an empty instruction or a float image breaks
    downstream policies in ways that look like model failure, which is the
    worst kind of bug in an evaluation harness.
    """
    perturbation = build_perturbation(name)
    result = perturbation(observation, 1.0, np.random.default_rng(7))
    for key, image in result.images.items():
        assert image.dtype == np.uint8, f"{name} changed dtype"
        assert image.shape == observation.images[key].shape
    assert result.instruction.strip(), f"{name} produced an empty instruction"


@pytest.mark.parametrize("severity", [-0.1, 1.5])
def test_severity_bounds_rejected(severity: float, observation: Observation) -> None:
    with pytest.raises(ValueError, match="severity"):
        Brightness()(observation, severity, np.random.default_rng(0))


def test_brightness_direction_affects_mean(observation: Observation) -> None:
    """Darkening must lower mean intensity and brightening must raise it."""
    rng = np.random.default_rng(0)
    base = observation.primary_image().mean()
    darker = Brightness(direction="dark")(observation, 1.0, rng).primary_image()
    brighter = Brightness(direction="bright")(observation, 1.0, rng).primary_image()
    assert darker.mean() < base
    assert brighter.mean() > base


def test_brightness_variants_have_distinct_names() -> None:
    """Both directions in one suite must not collide on name.

    They did collide at first, and the runner silently evaluated one of them
    twice under the other's label. The results looked plausible, which is what
    made it worth a regression test.
    """
    assert Brightness(direction="dark").name != Brightness(direction="bright").name


def test_severity_is_monotone(observation: Observation) -> None:
    """Higher severity must corrupt at least as much, measured as pixel distance."""
    base = observation.primary_image().astype(np.float32)
    distances = []
    for severity in (0.25, 0.5, 0.75, 1.0):
        out = Brightness(direction="dark")(
            observation, severity, np.random.default_rng(3)
        )
        distances.append(float(np.abs(out.primary_image() - base).mean()))
    assert distances == sorted(distances)


def test_occlusion_covers_more_at_higher_severity(observation: Observation) -> None:
    def changed_fraction(severity: float) -> float:
        out = Occlusion()(observation, severity, np.random.default_rng(5))
        return float(
            (out.primary_image() != observation.primary_image()).any(axis=2).mean()
        )

    assert changed_fraction(1.0) > changed_fraction(0.25)


def test_paraphrase_preserves_word_count(observation: Observation) -> None:
    """Synonym substitution replaces words, it does not add or drop them."""
    out = Paraphrase()(observation, 1.0, np.random.default_rng(11))
    assert len(out.instruction.split()) == len(observation.instruction.split())


def test_typos_leave_instruction_recoverable(observation: Observation) -> None:
    """At full severity the instruction is damaged but not destroyed.

    Past roughly 20 percent character corruption a human could not recover the
    task either, and the axis would stop measuring robustness.
    """
    out = Typos()(observation, 1.0, np.random.default_rng(13))
    assert out.instruction != observation.instruction
    assert len(out.instruction) >= 0.5 * len(observation.instruction)


def test_compose_applies_every_component(observation: Observation) -> None:
    composed = Compose([Brightness(direction="dark"), Paraphrase()])
    out = composed(observation, 1.0, np.random.default_rng(17))
    assert out.primary_image().mean() < observation.primary_image().mean()
    assert "brightness" in composed.name and "paraphrase" in composed.name


def test_every_suite_includes_the_baseline() -> None:
    """A suite without the clean baseline would leave curves unanchored."""
    for suite_name in ("smoke", "visual", "language", "field", "full"):
        names = [p.name for p in build_suite(suite_name)]
        assert "clean" in names, f"suite '{suite_name}' is missing the baseline"


def test_suite_names_are_unique() -> None:
    """Two perturbations sharing a name in one suite would overwrite each other."""
    for suite_name in ("visual", "language", "field", "full"):
        names = [p.name for p in build_suite(suite_name)]
        assert len(names) == len(set(names)), f"duplicate names in '{suite_name}'"


def test_unknown_perturbation_raises() -> None:
    with pytest.raises(KeyError, match="Unknown perturbation"):
        build_perturbation("not_a_real_perturbation")
