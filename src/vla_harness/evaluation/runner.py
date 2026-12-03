"""Rollout loop and grid runner.

Two guarantees shape the design.

**Determinism.** Every episode seed is derived from the condition and the
episode index, never from a global counter. Two runs of the harness evaluate
byte-identical episodes, and the clean baseline runs on the same seeds as the
perturbed conditions, so a difference between them is caused by the
perturbation and nothing else.

**Resumability.** Results append to JSONL as each condition finishes. A grid of
several policies across a dozen perturbations and five severities is hours of
GPU time, and losing it to a crash at 90 percent is not acceptable. Re-running
the same command skips conditions already on disk.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from vla_harness.core import EvalCondition, FailureMode, Trajectory
from vla_harness.evaluation.environment import Environment
from vla_harness.perturbations.base import Perturbation
from vla_harness.policies.base import Policy
from vla_harness.policies.color_tracker import OraclePolicy


def derive_seed(condition: EvalCondition, episode: int) -> int:
    """Deterministic seed for one episode of one condition.

    Hashing the condition key with the episode index means the seed does not
    depend on iteration order, on how many conditions ran before, or on how the
    grid was sharded across machines. Episode 7 of a condition is the same
    episode whether it ran first or last.
    """
    payload = f"{condition.key}|{episode}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big")


def baseline_seed(condition: EvalCondition, episode: int) -> int:
    """Seed shared with the clean baseline of the same policy and task.

    The environment is reset with this, so the perturbed run and the clean run
    face the identical scene. Only the corruption differs.
    """
    clean = EvalCondition(
        policy_name=condition.policy_name,
        task=condition.task,
        perturbation_name="clean",
        severity=0.0,
    )
    return derive_seed(clean, episode)


@dataclass(slots=True)
class RunConfig:
    """How a grid is executed."""

    episodes_per_condition: int = 30
    """Episodes per cell. Thirty gives a 95 percent interval roughly 0.35 wide
    at a 50 percent success rate. Use ``metrics.required_episodes`` to size this
    against the effect you need to resolve, rather than guessing."""

    max_steps: int | None = None
    """Override the environment's episode cap."""

    output_dir: Path = Path("results")
    resume: bool = True
    verbose: bool = True


def rollout(
    policy: Policy,
    env: Environment,
    perturbation: Perturbation,
    severity: float,
    seed: int,
    episode_id: str,
    max_steps: int | None = None,
) -> Trajectory:
    """Run one episode and record everything needed to analyze it later.

    The perturbation is applied to every observation before the policy sees it,
    and never to the environment's internal state. The task stays exactly as
    hard; only what the policy can perceive changes. That separation is what
    makes a degradation curve attributable to perception rather than to the
    task.
    """
    rng = np.random.default_rng(seed)
    limit = max_steps if max_steps is not None else env.max_steps

    trajectory = Trajectory(
        episode_id=episode_id,
        task=env.task,
        instruction="",
        policy_name=policy.name,
        perturbation_name=perturbation.name,
        severity=severity,
        seed=seed,
    )

    try:
        observation = env.reset(seed)
        trajectory.instruction = observation.instruction

        with policy.episode():
            # Bound inside the episode scope, because entering it calls
            # reset() and reset() clears the goal. Binding before the scope
            # silently leaves the oracle blind, which reads as a broken
            # control rather than a bug.
            if isinstance(policy, OraclePolicy) and hasattr(env, "goal_state"):
                policy.bind_goal(env.goal_state())

            for _ in range(limit):
                corrupted = perturbation(observation, severity, rng)
                output = policy.act(corrupted)
                action = (
                    output.actions[0] if output.is_chunked else output.actions
                )

                observation, reward, done, info = env.step(action)

                trajectory.actions.append(np.asarray(action, dtype=np.float32))
                trajectory.rewards.append(float(reward))
                trajectory.latencies_ms.append(output.latency_ms)

                if info.get("unsafe"):
                    trajectory.failure_mode = FailureMode.UNSAFE
                    break
                if done:
                    trajectory.success = bool(info.get("success", False))
                    break

    except Exception as exc:  # noqa: BLE001 - one bad episode must not kill a grid
        trajectory.failure_mode = FailureMode.ENV_ERROR
        trajectory.metadata["error"] = f"{type(exc).__name__}: {exc}"

    if trajectory.success:
        trajectory.failure_mode = FailureMode.SUCCESS
    return trajectory


def build_grid(
    policies: list[Policy],
    perturbations: list[Perturbation],
    severities: list[float],
    task: str,
) -> list[EvalCondition]:
    """Enumerate the conditions to evaluate.

    The clean baseline is emitted once per policy rather than once per
    perturbation. Every perturbation at severity 0 is the same identity run, and
    re-running it per axis would waste a large share of the compute on a grid
    this shape.
    """
    conditions: list[EvalCondition] = []
    for policy in policies:
        conditions.append(
            EvalCondition(policy.name, task, "clean", 0.0)
        )
        for perturbation in perturbations:
            if perturbation.name == "clean":
                continue
            for severity in severities:
                if severity == 0.0:
                    continue
                conditions.append(
                    EvalCondition(
                        policy.name, task, perturbation.name, float(severity)
                    )
                )
    return conditions


class GridRunner:
    """Executes a grid of conditions with checkpointing."""

    def __init__(
        self,
        env_factory: Callable[[], Environment],
        config: RunConfig | None = None,
    ):
        """
        Args:
            env_factory: Called to build a fresh environment. A factory rather
                than an instance so that a crashed simulator can be rebuilt
                mid-run without losing the rest of the grid.
        """
        self.env_factory = env_factory
        self.config = config or RunConfig()
        self.config.output_dir = Path(self.config.output_dir)
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def results_path(self) -> Path:
        return self.config.output_dir / "trajectories.jsonl"

    def completed_conditions(self) -> set[str]:
        """Condition keys already present on disk.

        A condition counts as complete only when its full episode count is
        present, so a run interrupted mid-condition is redone rather than left
        with a short sample that would silently widen its interval.
        """
        if not self.results_path.exists():
            return set()
        counts: dict[str, int] = {}
        with self.results_path.open() as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # Truncated final line from an interrupted run.
                key = record.get("condition_key")
                if key:
                    counts[key] = counts.get(key, 0) + 1
        return {
            key
            for key, count in counts.items()
            if count >= self.config.episodes_per_condition
        }

    def run(
        self,
        policies: list[Policy],
        perturbations: list[Perturbation],
        severities: list[float],
    ) -> Path:
        """Execute the grid, appending results as each condition finishes.

        Returns:
            Path to the JSONL results file.
        """
        env = self.env_factory()
        conditions = build_grid(policies, perturbations, severities, env.task)
        by_name = {p.name: p for p in policies}
        perturbation_by_name = {p.name: p for p in perturbations}

        done = self.completed_conditions() if self.config.resume else set()
        todo = [c for c in conditions if c.key not in done]

        if self.config.verbose:
            skipped = len(conditions) - len(todo)
            print(
                f"Grid: {len(conditions)} conditions, "
                f"{self.config.episodes_per_condition} episodes each"
                + (f" ({skipped} already complete)" if skipped else "")
            )

        started = time.time()
        with self.results_path.open("a") as handle:
            for index, condition in enumerate(todo, start=1):
                policy = by_name[condition.policy_name]
                perturbation = (
                    perturbation_by_name.get(condition.perturbation_name)
                    or perturbation_by_name["clean"]
                )

                successes = 0
                for episode in range(self.config.episodes_per_condition):
                    trajectory = rollout(
                        policy=policy,
                        env=env,
                        perturbation=perturbation,
                        severity=condition.severity,
                        seed=baseline_seed(condition, episode),
                        episode_id=f"{condition.key}#{episode}",
                        max_steps=self.config.max_steps,
                    )
                    successes += int(trajectory.success)
                    handle.write(
                        json.dumps(_serialize(trajectory, condition)) + "\n"
                    )
                handle.flush()

                if self.config.verbose:
                    rate = successes / self.config.episodes_per_condition
                    elapsed = time.time() - started
                    print(
                        f"  [{index}/{len(todo)}] {condition.key:<52} "
                        f"{rate:>6.1%}  ({elapsed:.0f}s)"
                    )

        env.close()
        return self.results_path


def _serialize(trajectory: Trajectory, condition: EvalCondition) -> dict:
    """Flatten a trajectory for JSONL.

    Actions are stored rounded to four decimals. Full precision roughly triples
    the file size and no metric here is sensitive below that, but the rounding
    is recorded so a later reader knows the arrays are lossy.
    """
    record = asdict(trajectory)
    record["failure_mode"] = trajectory.failure_mode.value
    record["actions"] = [
        np.asarray(a, dtype=np.float32).round(4).tolist()
        for a in trajectory.actions
    ]
    record["rewards"] = [round(r, 4) for r in trajectory.rewards]
    record["latencies_ms"] = [round(x, 3) for x in trajectory.latencies_ms]
    record["condition_key"] = condition.key
    record["action_precision"] = 4
    return record


def load_trajectories(path: Path | str) -> Iterator[Trajectory]:
    """Stream trajectories back from JSONL.

    A generator because a large grid produces a file too big to hold in memory
    comfortably, and every metric in this package consumes a list it can build
    per condition rather than all at once.
    """
    path = Path(path)
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            yield Trajectory(
                episode_id=record["episode_id"],
                task=record["task"],
                instruction=record["instruction"],
                policy_name=record["policy_name"],
                perturbation_name=record["perturbation_name"],
                severity=record["severity"],
                seed=record["seed"],
                actions=[
                    np.asarray(a, dtype=np.float32) for a in record["actions"]
                ],
                rewards=record["rewards"],
                latencies_ms=record["latencies_ms"],
                success=record["success"],
                failure_mode=FailureMode(record["failure_mode"]),
                metadata=record.get("metadata", {}),
            )
