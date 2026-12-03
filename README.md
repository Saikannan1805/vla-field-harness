# VLA Field Harness

An evaluation harness that measures how vision-language-action policies degrade
when conditions stop being clean.

A VLA that scores well on a benchmark can still be unusable outdoors. The light
changes, dust kicks up, the camera mount gets knocked, and the operator phrases
the task differently than the annotator did. This harness measures what happens
then, reports it with the uncertainty that the sample size actually supports,
and says *how* the policy failed rather than only that it did.

Built after reading the December 2026 MultiNet benchmark, which found that no
current VLA shows consistent generality, and that π0 lost the ability to produce
text after action training. Evaluating these models properly is an open problem.
This is a tool for doing it systematically.

---

## What it measures

**Degradation curves.** Success rate against perturbation severity, with 95
percent Wilson intervals. Reduced to three numbers: retention at full severity,
normalized area under the curve, and the interpolated severity at which success
first falls below half of baseline.

**Inference latency against control-rate targets.** A policy that needs 80 ms
per forward pass cannot run a 50 Hz control loop, however good its success rate
is. Chunking policies amortize one forward pass over many steps, so the harness
reports both the raw and the sustainable rate, and judges targets on p95 rather
than the median, because a controller that misses its deadline one step in
twenty is not running at that rate.

**Motion quality, including the chunk seam.** When a chunking policy commits to
a block of future actions and then replans, the first action of the new chunk
can jump away from the last action of the old one. The robot executed a plan
made for a world that has since moved. The discontinuity ratio measures the size
of that jump against the within-chunk step size, which separates *the model is
wrong* from *the model is stale*. Those have different fixes.

**Failure mode shift.** A falling success rate says the policy got worse. The
taxonomy says how.

---

## The result it produces

From a run of 3,650 episodes across 146 conditions. The policy under test is the
bundled colour-tracking reference, not a VLA — see
[Reference policy](#the-reference-policy-is-not-a-vla).

| Perturbation | Robustness area | Retention | Breaks at | Significant |
|---|---|---|---|---|
| sensor_noise | 0.475 | 8% | 0.48 | yes |
| dust | 0.545 | 0% | 0.62 | yes |
| dusk *(composed)* | 0.585 | 16% | 0.61 | yes |
| brightness_dark | 0.625 | 0% | 0.62 | yes |
| midday_glare *(composed)* | 0.665 | 24% | 0.63 | yes |
| glare | 0.920 | 44% | 0.97 | yes |
| occlusion | 1.000 | 100% | never | no |
| paraphrase | 1.000 | 100% | never | no |

Two things in that table are worth more than the ranking.

**Composed conditions break earlier than their parts.** The `dusk` condition is
just darkening plus sensor noise, and it degrades faster than either axis alone.
Single-axis curves overstate robustness, because real degradation does not
arrive one variable at a time.

**Rows marked not significant are reported, not hidden.** Occlusion and the
language axes show no measurable effect on this policy at n=25. The harness says
so rather than presenting a flat line as a robustness finding.

### What the failure taxonomy adds

Going from clean to full severity, success falls 44 points. Where it goes:

| Mode | Clean | Severity 1.0 | Change |
|---|---|---|---|
| success | 100% | 56% | −44 pts |
| **stalled** | 0% | 26% | **+26 pts** |
| timeout | 0% | 15% | +15 pts |
| repetitive | 0% | 2% | +2 pts |
| divergent | 0% | 1% | +1 pt |

Most of the loss is **stalls**, not wrong actions. The policy stopped commanding
motion rather than moving confidently in the wrong direction. That points at
perception losing the scene, not at the action head. A success rate alone cannot
tell you which, and the two need different fixes.

---

## Install and run

```bash
pip install -e .            # harness only, no GPU, no torch
pip install -e '.[models]'  # adds the OpenVLA and SmolVLA adapters
```

```bash
# Size the run before spending compute on it
vla-harness plan --suite full --expected-rate 0.5 --ci-width 0.2

# Execute a grid
vla-harness run --policies color_tracker oracle --suite full --episodes 25

# Build the report
vla-harness report --results results/trajectories.jsonl
```

The report is one self-contained HTML file with inline SVG plots. No image
assets, no plotting dependency, and it diffs cleanly in git.

Runs are resumable. Results append to JSONL as each condition finishes, and
re-running the same command skips conditions already on disk. A full grid is
hours of GPU time and losing it at 90 percent to a crash is not acceptable.

### `plan` before you run

```
$ vla-harness plan --suite full --expected-rate 0.5 --ci-width 0.2
Conditions:            73

To pin a 50% success rate to a 20%-wide 95% interval you need
96 episodes per condition.
Total episodes:        7,008

Most published VLA tables use 10 to 20 episodes per cell. At that
size a 15-point difference in success rate is usually inside the
confidence interval.
```

---

## Running a real checkpoint

Two adapters ship with the harness. Both need a GPU.

```bash
vla-harness run --policies smolvla oracle --suite field --episodes 30
```

| Adapter | Model | Action decoder | Per forward pass |
|---|---|---|---|
| `smolvla` | SmolVLA 450M via LeRobot | flow-matching chunk | up to 50 actions |
| `openvla` | OpenVLA 7B via transformers | autoregressive tokens, 256 bins/dim | 1 action |

Always run `oracle` alongside. It ignores the camera entirely, so its curve is
flat across every visual perturbation by construction. When the learned policy's
curve falls and the oracle's stays level, the drop is attributable to the
perturbation rather than to the task getting harder.

Adding your own model is one class:

```python
from vla_harness.policies import Policy, register_policy

@register_policy("my_model")
class MyPolicy(Policy):
    name = "my_model"

    def predict(self, observation):
        return self.model(observation.images["primary"], observation.instruction)
```

Latency measurement, chunk caching and episode reset are handled by the base
class, so every adapter reports timings the same way and the numbers stay
comparable.

---

## Design decisions worth defending

**Severity 0 is an exact identity, enforced by a test over every registered
perturbation.** The baseline is the same episode the perturbed runs saw, so any
drop in the curve is caused by the perturbation and not by a different rollout.

**Perturbed runs share the baseline's seed.** The scene is identical; only what
the policy can perceive changes. The task stays exactly as hard.

**Seeds are derived by hashing the condition key with the episode index.** Not
from a global counter. Episode 7 of a condition is the same episode whether it
ran first, ran last, or ran on a different machine as part of a sharded grid.

**Environment errors leave the success-rate denominator.** Charging an
infrastructure crash against a policy makes a flaky simulator look like a weak
model, and that error compounds across a large grid.

**Every rate carries a Wilson interval.** The normal approximation produces
bounds outside [0, 1] at the rates these evaluations actually hit. The report
refuses to call out a difference whose intervals overlap.

**Failure rules are decidable from the recorded trajectory.** Watching rollout
videos does not scale past a few dozen episodes. The whole taxonomy recomputes
over thousands of episodes in seconds, and can be re-run after the rules change
without touching a GPU.

**`torch` is imported in exactly one module.** The test suite, the analysis half
and the report generator all run on a laptop with no GPU and no model weights.

---

## The reference policy is not a VLA

The bundled `color_tracker` is **not** a VLA, and no result from it says anything
about OpenVLA, SmolVLA or any other model. It is a reference implementation with
the same *information dependency* as a VLA: it reads the camera to find where to
go and reads the instruction to decide which target counts.

It exists so that the repository runs end to end with no GPU, no checkpoint and
no simulator, and so the perturbation suite can be validated before compute is
spent. If a pixel-reading policy is untouched by a perturbation suite, the suite
is not testing anything.

Its honest limitation: colour thresholding has no semantics. It degrades under
dust and glare for roughly the same reason a VLA does, and under paraphrase for
a much shallower reason, since it only needs the colour word to survive. Treat
its language curves as a lower bound on difficulty, not as a prediction.

---

## Limitations

- **Simulation only.** Nothing here was measured on a physical robot. Sim-to-real
  gaps on contact dynamics and lighting are large and no metric here captures
  them.
- **Perturbations are synthetic.** Rendered glare, dust and blur approximate
  field conditions, calibrated by eye rather than against photometric
  measurements from an actual site.
- **Latency is host-specific.** On-robot compute will differ, usually for the
  worse.
- **Language perturbations are rule-based.** An LLM would paraphrase more
  naturally, but then the benchmark would depend on a second model's behaviour,
  which is not a tradeoff worth making for a robustness axis.

---

## Development

```bash
pip install -e '.[dev]'
pytest                      # 100 tests, no GPU required, runs in seconds
ruff check src tests
mypy src
```

Two bugs in this repository were found by its own tests and are now regression
cases: the two `Brightness` variants shared a name and silently collided in the
grid, and the failure classifier labelled stalls as repetitive because all-zero
actions are trivially a period-1 cycle.

## License

MIT
