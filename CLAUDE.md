# CLAUDE.md

Context for Claude Code working in this repository.

## What this is

An evaluation harness that measures how vision-language-action (VLA) policies
degrade under outdoor field conditions. It perturbs what a policy can perceive,
measures where success collapses, and reports *how* the policy failed rather
than only that it did.

The motivating domain is outdoor robotics on solar construction sites: glare off
panel glass, airborne dust, chassis vibration on graded ground, crew walking
through frame, operators phrasing commands their own way. The perturbation axes
were chosen from that domain, not from a generic image-corruption benchmark.

## Honest-claims boundary

These are not style preferences. Violating any of them makes the project
dishonest, and the whole value of an evaluation tool is that its claims hold up.

- **Everything here is simulation.** Nothing has run on a physical robot. Never
  write or imply otherwise, in code, docs, commit messages or the report.
- **`color_tracker` is NOT a VLA.** It is a colour-thresholding reference policy
  that shares a VLA's *information dependency* (pixels plus instruction) and
  nothing else. No result from it says anything about OpenVLA, SmolVLA or any
  learned model. The README has a section on this. Keep it.
- **The HuggingFace adapters are untested.** `policies/huggingface_vla.py` was
  written without GPU access and without reaching huggingface.co. Treat it as a
  reasonable starting point, not working code. Say so when it comes up.
- **The Dockerfile is untested.** No Docker daemon was available when it was
  written. Build it once before claiming it works.
- **Never invent numbers.** Every figure in the README came from an actual run.
  If a number is needed and no run produced it, run the harness.
- **Report what is not significant.** When confidence intervals overlap, the
  report says so instead of presenting a point estimate as a finding. Do not
  "clean up" those rows.

## Invariants

Breaking any of these silently invalidates results. Several have regression
tests; add one if you touch these areas.

1. **Severity 0.0 is an exact identity.** Enforced in `Perturbation.__call__`
   and tested across every registered perturbation. The baseline must be the
   same episode the perturbed runs saw.
2. **Perturbed runs share the baseline's seed.** `baseline_seed()` in
   `evaluation/runner.py`. The scene is identical; only perception changes. This
   is what makes a degradation curve attributable.
3. **Seeds are derived by hashing the condition key with the episode index.**
   Never from a global counter. Episode 7 of a condition is the same episode
   regardless of iteration order or sharding.
4. **Environment errors leave the success-rate denominator.** A flaky simulator
   must not look like a weak model.
5. **`torch` is imported in exactly one module**
   (`policies/huggingface_vla.py`), and only inside functions. The tests, the
   analysis path and the report generator all run with no GPU and no torch. CI
   installs without the `models` extra specifically to enforce this.
6. **Every success rate carries a Wilson interval.** Not the normal
   approximation, which produces bounds outside [0, 1] at the rates these
   evaluations actually hit.
7. **Failure rules are decidable from the recorded trajectory alone.** No rule
   may require watching video or re-running a policy. The taxonomy must
   recompute over thousands of episodes in seconds.
8. **Perturbation names are unique within a suite.** Two perturbations sharing a
   name silently overwrite each other in the runner's lookup.

## Architecture

```
core.py                 Shared dataclasses. Everything crossing a module
                        boundary is defined here.
policies/               Adapters. Every model looks identical to the runner.
  base.py               Policy, ChunkingPolicy. Latency measurement and chunk
                        caching live here so adapters stay thin.
  baselines.py          scripted, replay, random
  color_tracker.py      color_tracker (vision+language reference), oracle
                        (the experimental control)
  huggingface_vla.py    openvla, smolvla. The only torch importer. UNTESTED.
perturbations/          Thirteen corruption axes plus composed field conditions.
  visual.py             Eight visual axes, NumPy only, no OpenCV or SciPy.
  language.py           Five instruction axes, rule-based and deterministic.
  suites.py             Named collections. `field()` holds the composed ones.
evaluation/
  environment.py        Environment ABC, plus ReachEnv (synthetic, renders a
                        real image so visual perturbations bite).
  runner.py             Rollout loop, seeding, resumable grid execution.
metrics/                success, latency, smoothness, degradation.
analysis/               Failure taxonomy and the HTML report generator.
```

### Why ReachEnv exists

So the repo runs end to end with no GPU, no checkpoint and no simulator. The
goal position lives only in the rendered pixels, never in the proprioceptive
state, so a vision-reading policy can solve it and a blind one cannot. That
asymmetry is what makes the visual axes genuinely informative. The `oracle`
policy is given ground truth and never reads an image, so its flat curve is the
experimental control.

## Commands

```bash
pip install -e ".[dev]"     # harness, tests, lint. No GPU needed.
pip install -e ".[models]"  # adds the torch-based adapters

pytest                      # 100 tests, seconds
ruff check src tests
mypy src --ignore-missing-imports

vla-harness plan --suite full --expected-rate 0.5 --ci-width 0.2
vla-harness run --policies color_tracker oracle --suite full --episodes 25
vla-harness report --results results/trajectories.jsonl
```

A full run is about 30 seconds on CPU. Runs are resumable: results append to
JSONL per condition, and re-running skips what is already on disk.

## Code conventions

- **Docstrings say why, not what.** The signature already says what. Explain the
  tradeoff, the failure it prevents, or the reason for the threshold.
- **Type hints everywhere.** `from __future__ import annotations` at the top.
- **NumPy only** in perturbations and metrics. No OpenCV, no SciPy, no pandas.
  Keeps the suite installable anywhere and auditable line by line.
- **New perturbations** subclass `Perturbation`, use the passed `rng` for every
  random draw, and are registered with `@register_perturbation`. The contract
  tests in `tests/test_perturbations.py` run against every registered one
  automatically.
- **New policies** subclass `Policy` or `ChunkingPolicy` and implement
  `predict` or `predict_chunk`. Do not time anything yourself; the base class
  handles it so every adapter's latency is comparable.
- **Tests assert against hand-computed values,** not against whatever the code
  returned when it was written.

## Prose style

Applies to README, docstrings, comments, commit messages and report copy.

- No em dashes. Use "to", a comma, or split the sentence.
- No comma before "and".
- No contractions. Write "I am", "do not", "it is".
- No AI-sounding filler: leverage, delve, showcase, straightforward, robust
  (as a vague compliment), "seamlessly", "cutting-edge".
- Short sentences. Break long ones in two.
- Specific over general. Name the number, the file, the failure.

## Bugs its own tests caught

Both are regression cases now. Worth preserving, and worth mentioning when
someone asks about the project.

1. **Brightness name collision.** `Brightness(direction="dark")` and
   `Brightness(direction="bright")` both had `name = "brightness"`. The runner's
   name lookup silently evaluated one twice under the other's label. Results
   looked plausible, which is what made it dangerous. Fixed by naming per
   direction. Test: `test_brightness_variants_have_distinct_names`.
2. **Stalls classified as repetitive.** All-zero actions are trivially a
   period-1 cycle, so the repetition rule claimed them before the stall rule
   ran, reporting the less informative label. Fixed by reordering the checks.
   Test: `test_stall_detected`.

## Current findings

From 3,650 episodes across 146 conditions, with `color_tracker` as the policy
under test. Reproduce with `scripts/reproduce.sh`.

- Under full-severity perturbation, success falls 44 points. **Most of that loss
  is stalls (+26 points), not wrong actions.** The policy stopped commanding
  motion rather than moving confidently in the wrong direction, which points at
  perception rather than the action head. A bare success rate cannot distinguish
  these, and they need different fixes.
- **Composed conditions break earlier than their parts.** `dusk` is darkening
  plus sensor noise; neither axis alone breaks the policy where the combination
  does. Single-axis curves overstate robustness.
- Sensor noise is the most damaging single axis (robustness area 0.475). The
  language axes show no significant effect on this policy, which is reported as
  not significant rather than as a robustness finding, because colour
  thresholding only needs the colour word to survive.

## Open work

- **Live deployment.** Planned as a FastAPI backend plus a Next.js frontend: a
  severity slider showing clean and corrupted frames side by side, and a live
  degradation curve filling in over SSE. Runs on CPU, free tier. Nothing new in
  the core; the web layer wraps what already works.
- **Report polish.** The oracle reports an absurd sustainable Hz because it is
  trivially fast. Needs a cap or a different format before anything is public.
- **Verify the HuggingFace adapters** on real hardware. Both isolate the model
  call in one method so an upstream signature change is a small fix.
- **Real-robot deployment** remains out of scope and unclaimed.
