"""Corruptions of the instruction channel.

Most robotics evaluation perturbs pixels and leaves the language alone. That
misses half of what a VLA conditions on. A site operator does not phrase a task
the way the teleoperation annotator did, and a model that matched on surface
wording rather than meaning fails on a rephrase that any human would follow.

These are deterministic given the episode seed, text-only, and need no model to
generate. A paraphrase from an LLM would be more natural but would make the
benchmark depend on a second model's behavior, which is not a tradeoff worth
making for a robustness axis.
"""

from __future__ import annotations

from dataclasses import replace

from vla_harness.core import Observation
from vla_harness.perturbations.base import Perturbation, register_perturbation

#: Verb and noun substitutions that preserve meaning for manipulation tasks.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "pick": ("grab", "take", "lift", "collect"),
    "place": ("put", "set", "position", "drop"),
    "move": ("shift", "relocate", "transfer"),
    "push": ("shove", "press", "nudge"),
    "open": ("unseal", "pull open"),
    "close": ("shut", "seal"),
    "put": ("place", "set", "lay"),
    "the": ("that", "the"),
    "block": ("cube", "brick", "block"),
    "panel": ("module", "panel", "plate"),
    "object": ("item", "thing", "piece"),
    "left": ("port side", "left-hand"),
    "right": ("starboard side", "right-hand"),
    "up": ("upward", "higher"),
    "down": ("downward", "lower"),
    "near": ("close to", "beside", "next to"),
}

#: Polite or hedging filler that carries no task content.
FILLER_PREFIXES: tuple[str, ...] = (
    "Could you please",
    "I need you to go ahead and",
    "When you get a chance,",
    "If possible,",
    "Go ahead and",
)

FILLER_SUFFIXES: tuple[str, ...] = (
    ", thanks",
    " when you are ready",
    ", carefully please",
    " and then stop",
)

#: Words safe to drop when compressing to a terse command.
STOPWORDS: frozenset[str] = frozenset(
    {"the", "a", "an", "to", "of", "and", "then", "please", "on", "in", "at"}
)


def _with_instruction(observation: Observation, instruction: str) -> Observation:
    return replace(observation, instruction=instruction)


@register_perturbation
class Paraphrase(Perturbation):
    """Replace words with meaning-preserving synonyms.

    Severity sets the fraction of eligible words substituted. A policy grounded
    in the scene is unaffected. One that keyed on the exact training phrasing
    degrades, and the slope of that degradation is a direct read on how much of
    the language backbone survived action fine-tuning.
    """

    name = "paraphrase"
    rationale = "Operators phrase the same task in different words."

    def apply(self, observation, severity, rng):
        words = observation.instruction.split()
        out: list[str] = []
        for word in words:
            stripped = word.lower().strip(".,!?;:")
            options = SYNONYMS.get(stripped)
            if options and rng.random() < severity:
                choice = options[int(rng.integers(0, len(options)))]
                if word[:1].isupper():
                    choice = choice.capitalize()
                out.append(choice)
            else:
                out.append(word)
        return _with_instruction(observation, " ".join(out))


@register_perturbation
class Verbosity(Perturbation):
    """Pad the instruction with polite filler that carries no task content.

    The task is unchanged. Only the token count and the position of the content
    words move. A model that attends properly ignores it.
    """

    name = "verbosity"
    rationale = "Natural speech wraps commands in politeness and hedging."

    def apply(self, observation, severity, rng):
        text = observation.instruction
        if rng.random() < severity:
            prefix = FILLER_PREFIXES[int(rng.integers(0, len(FILLER_PREFIXES)))]
            body = text[0].lower() + text[1:] if text else text
            text = f"{prefix} {body}"
        if rng.random() < severity:
            suffix = FILLER_SUFFIXES[int(rng.integers(0, len(FILLER_SUFFIXES)))]
            text = text.rstrip(".") + suffix
        return _with_instruction(observation, text)


@register_perturbation
class Terseness(Perturbation):
    """Strip the instruction down to content words.

    The opposite failure from verbosity. Radio traffic on a noisy site is
    clipped, and "pick red block" has to work as well as the full sentence.
    """

    name = "terseness"
    rationale = "Clipped radio-style commands from site crew."

    def apply(self, observation, severity, rng):
        words = observation.instruction.split()
        kept = [
            w
            for w in words
            if w.lower().strip(".,!?;:") not in STOPWORDS or rng.random() > severity
        ]
        if not kept:
            kept = words[:1]
        return _with_instruction(observation, " ".join(kept))


@register_perturbation
class Typos(Perturbation):
    """Character-level noise from typed instructions.

    Transpositions, drops and adjacent-key substitutions. Tests whether the
    tokenizer and language backbone still recover the intent, which is a
    question about the pretrained model rather than about the action head.
    """

    name = "typos"
    rationale = "Instructions typed quickly into a field tablet."

    #: QWERTY adjacency used for realistic substitutions.
    _NEIGHBORS: dict[str, str] = {
        "a": "qwsz", "b": "vghn", "c": "xdfv", "d": "serfcx", "e": "wsdr",
        "f": "drtgvc", "g": "ftyhbv", "h": "gyujnb", "i": "ujko", "j": "huikmn",
        "k": "jiolm", "l": "kop", "m": "njk", "n": "bhjm", "o": "iklp",
        "p": "ol", "q": "wa", "r": "edft", "s": "awedxz", "t": "rfgy",
        "u": "yhji", "v": "cfgb", "w": "qase", "x": "zsdc", "y": "tghu",
        "z": "asx",
    }

    def __init__(self, max_rate: float = 0.15, **params):
        """
        Args:
            max_rate: Fraction of characters corrupted at severity 1.0. Kept
                low because past roughly 20 percent the instruction stops being
                recoverable by a human, and the axis stops measuring robustness.
        """
        super().__init__(max_rate=max_rate, **params)
        self.max_rate = float(max_rate)

    def apply(self, observation, severity, rng):
        rate = self.max_rate * severity
        chars = list(observation.instruction)
        i = 0
        out: list[str] = []
        while i < len(chars):
            char = chars[i]
            if char.isalpha() and rng.random() < rate:
                mode = int(rng.integers(0, 3))
                if mode == 0 and i + 1 < len(chars):  # transpose
                    out.append(chars[i + 1])
                    out.append(char)
                    i += 2
                    continue
                if mode == 1:  # drop
                    i += 1
                    continue
                neighbors = self._NEIGHBORS.get(char.lower())
                if neighbors:
                    char = neighbors[int(rng.integers(0, len(neighbors)))]
            out.append(char)
            i += 1
        text = "".join(out).strip()
        return _with_instruction(observation, text or observation.instruction)


@register_perturbation
class DistractorClause(Perturbation):
    """Prepend context that is true but irrelevant to the action.

    The hardest language axis. The model has to find the executable command
    inside a longer utterance. Failure here looks like attending to the wrong
    noun, which shows up as the policy reaching for the distractor object.
    """

    name = "distractor"
    rationale = "Operators narrate context before giving the actual command."

    _CLAUSES: tuple[str, ...] = (
        "The row to the north is already finished, so",
        "Ignore the pallet by the fence, and",
        "The crew is on break, meanwhile",
        "We already logged the last panel, now",
        "Skip the damaged module for now, instead",
    )

    def apply(self, observation, severity, rng):
        if rng.random() > severity:
            return observation
        clause = self._CLAUSES[int(rng.integers(0, len(self._CLAUSES)))]
        text = observation.instruction
        body = text[0].lower() + text[1:] if text else text
        return _with_instruction(observation, f"{clause} {body}")
