"""End-to-end tests for the rollout loop, determinism and failure classification."""

from __future__ import annotations

import numpy as np
import pytest

from vla_harness.analysis.failures import classify
from vla_harness.core import EvalCondition, FailureMode, Trajectory
from vla_harness.evaluation import ReachEnv, rollout
from vla_harness.evaluation.runner import (
    GridRunner,
    RunConfig,
    baseline_seed,
    build_grid,
    derive_seed,
    load_trajectories,
)
from vla_harness.perturbations import Brightness, Identity, build_suite
from vla_harness.policies import build_policy


class TestSeeding:
    def test_seed_depends_only_on_condition_and_episode(self) -> None:
        condition = EvalCondition("p", "reach", "dust", 0.5)
        assert derive_seed(condition, 3) == derive_seed(condition, 3)
        assert derive_seed(condition, 3) != derive_seed(condition, 4)

    def test_different_conditions_get_different_seeds(self) -> None:
        a = EvalCondition("p", "reach", "dust", 0.5)
        b = EvalCondition("p", "reach", "glare", 0.5)
        assert derive_seed(a, 0) != derive_seed(b, 0)

    def test_perturbed_runs_share_the_baseline_scene(self) -> None:
        """This is what makes a degradation curve attributable.

        Every severity of every axis must face the same episode the clean
        baseline faced. If the scenes differed, a drop in success could be the
        perturbation or could be a harder scene, and the curve would mean
        nothing.
        """
        clean = EvalCondition("p", "reach", "clean", 0.0)
        dusty = EvalCondition("p", "reach", "dust", 0.75)
        glary = EvalCondition("p", "reach", "glare", 0.25)
        assert baseline_seed(clean, 5) == baseline_seed(dusty, 5)
        assert baseline_seed(dusty, 5) == baseline_seed(glary, 5)


class TestReachEnv:
    def test_reset_is_deterministic(self) -> None:
        env = ReachEnv()
        a = env.reset(seed=11)
        b = env.reset(seed=11)
        np.testing.assert_array_equal(a.primary_image(), b.primary_image())
        assert a.instruction == b.instruction

    def test_goal_is_only_in_the_pixels(self) -> None:
        """Proprioception carries the agent, never the goal.

        If the goal leaked into the state vector, a blind policy could solve
        the task and every visual perturbation axis would read as flat.
        """
        env = ReachEnv()
        observation = env.reset(seed=3)
        assert observation.state is not None
        assert len(observation.state) == 2
        np.testing.assert_allclose(
            observation.state, env._agent, atol=1e-6  # noqa: SLF001
        )
        assert not np.allclose(observation.state, env.goal_state())

    def test_instruction_names_the_goal_colour(self) -> None:
        env = ReachEnv()
        observation = env.reset(seed=4)
        assert any(c in observation.instruction for c in ReachEnv.COLORS)

    def test_episode_terminates_at_the_cap(self) -> None:
        env = ReachEnv(max_steps=5)
        env.reset(seed=0)
        done = False
        steps = 0
        while not done and steps < 20:
            _, _, done, _ = env.step(np.zeros(2, dtype=np.float32))
            steps += 1
        assert steps == 5


class TestRollout:
    def test_oracle_solves_the_clean_task(self) -> None:
        """The experimental control must work, or nothing below it is readable."""
        policy = build_policy("oracle")
        env = ReachEnv()
        successes = sum(
            rollout(
                policy, env, Identity(), 0.0, seed=s, episode_id=f"e{s}"
            ).success
            for s in range(10)
        )
        assert successes >= 9

    def test_oracle_is_blind_to_visual_perturbation(self) -> None:
        """It never reads an image, so its curve must be flat by construction."""
        policy = build_policy("oracle")
        env = ReachEnv()
        successes = sum(
            rollout(
                policy, env, Brightness(direction="dark"), 1.0, seed=s,
                episode_id=f"e{s}",
            ).success
            for s in range(10)
        )
        assert successes >= 9

    def test_vision_policy_degrades_when_pixels_are_destroyed(self) -> None:
        """Confirms the perturbation axes remove information that matters.

        A suite that leaves a pixel-reading policy untouched is not testing
        anything, so this is a test of the harness rather than of the policy.
        """
        policy = build_policy("color_tracker")
        env = ReachEnv()

        def rate(severity: float) -> float:
            return sum(
                rollout(
                    policy, env, Brightness(direction="dark"), severity,
                    seed=s, episode_id=f"e{s}",
                ).success
                for s in range(10)
            ) / 10

        assert rate(0.0) > rate(1.0)

    def test_an_exception_fails_one_episode_not_the_grid(self) -> None:
        class Exploding(ReachEnv):
            def step(self, action):
                raise RuntimeError("simulator died")

        trajectory = rollout(
            build_policy("oracle"), Exploding(), Identity(), 0.0, 0, "e0"
        )
        assert trajectory.failure_mode is FailureMode.ENV_ERROR
        assert "simulator died" in trajectory.metadata["error"]

    def test_latency_is_recorded_per_step(self) -> None:
        trajectory = rollout(
            build_policy("color_tracker"), ReachEnv(), Identity(), 0.0, 0, "e0"
        )
        assert len(trajectory.latencies_ms) == trajectory.length
        assert all(x >= 0 for x in trajectory.latencies_ms)


class TestGrid:
    def test_baseline_emitted_once_per_policy(self) -> None:
        """Re-running the identity condition per axis would waste most of a grid."""
        policies = [build_policy("oracle")]
        perturbations = build_suite("visual")
        conditions = build_grid(policies, perturbations, [0.5, 1.0], "reach")
        cleans = [c for c in conditions if c.perturbation_name == "clean"]
        assert len(cleans) == 1

    def test_grid_size_is_what_it_should_be(self) -> None:
        policies = [build_policy("oracle"), build_policy("random")]
        perturbations = build_suite("smoke")  # clean + 2 axes
        conditions = build_grid(policies, perturbations, [0.5, 1.0], "reach")
        # 2 policies * (1 baseline + 2 axes * 2 severities)
        assert len(conditions) == 2 * (1 + 2 * 2)


class TestPersistence:
    def test_roundtrip_preserves_results(self, tmp_path) -> None:
        runner = GridRunner(
            env_factory=ReachEnv,
            config=RunConfig(
                episodes_per_condition=3, output_dir=tmp_path, verbose=False
            ),
        )
        path = runner.run(
            [build_policy("oracle")], build_suite("smoke"), [1.0]
        )
        loaded = list(load_trajectories(path))
        assert loaded
        assert all(isinstance(t, Trajectory) for t in loaded)
        assert all(t.length > 0 for t in loaded)

    def test_resume_skips_completed_conditions(self, tmp_path) -> None:
        config = RunConfig(
            episodes_per_condition=3, output_dir=tmp_path, verbose=False
        )
        runner = GridRunner(env_factory=ReachEnv, config=config)
        runner.run([build_policy("oracle")], build_suite("smoke"), [1.0])
        first = len(list(load_trajectories(runner.results_path)))

        runner.run([build_policy("oracle")], build_suite("smoke"), [1.0])
        second = len(list(load_trajectories(runner.results_path)))
        assert second == first, "resume re-ran conditions already on disk"

    def test_partial_condition_is_not_treated_as_complete(self, tmp_path) -> None:
        """A run interrupted mid-condition must redo it, not keep a short sample."""
        runner = GridRunner(
            env_factory=ReachEnv,
            config=RunConfig(
                episodes_per_condition=10, output_dir=tmp_path, verbose=False
            ),
        )
        runner.results_path.write_text(
            '{"condition_key": "oracle/reach/clean@0.00"}\n'
        )
        assert "oracle/reach/clean@0.00" not in runner.completed_conditions()


class TestFailureClassification:
    def _traj(self, actions: list, success: bool = False) -> Trajectory:
        return Trajectory(
            episode_id="t", task="reach", instruction="go", policy_name="p",
            perturbation_name="clean", severity=0.0, seed=0,
            actions=[np.asarray(a, dtype=np.float32) for a in actions],
            success=success,
        )

    def test_success_passes_through(self) -> None:
        assert classify(self._traj([[0.1, 0.1]], success=True)) is FailureMode.SUCCESS

    def test_stall_detected(self) -> None:
        assert classify(self._traj([[0.0, 0.0]] * 30)) is FailureMode.STALLED

    def test_saturated_actions_read_as_divergent(self) -> None:
        assert classify(self._traj([[1.0, 1.0]] * 30)) is FailureMode.DIVERGENT

    def test_cycle_detected(self) -> None:
        cycle = [[0.5, 0.0], [-0.5, 0.0]] * 20
        assert classify(self._traj(cycle)) is FailureMode.REPETITIVE

    def test_varied_motion_falls_back_to_timeout(self) -> None:
        rng = np.random.default_rng(0)
        noisy = [rng.uniform(-0.6, 0.6, 2).tolist() for _ in range(40)]
        assert classify(self._traj(noisy)) is FailureMode.TIMEOUT

    def test_empty_episode_is_an_env_error(self) -> None:
        assert classify(self._traj([])) is FailureMode.ENV_ERROR


def test_report_builds_from_a_real_run(tmp_path) -> None:
    """Smoke test over the whole pipeline, from rollout to rendered HTML."""
    from vla_harness.analysis.report import build_report

    runner = GridRunner(
        env_factory=ReachEnv,
        config=RunConfig(
            episodes_per_condition=4, output_dir=tmp_path, verbose=False
        ),
    )
    path = runner.run(
        [build_policy("color_tracker"), build_policy("oracle")],
        build_suite("smoke"),
        [0.5, 1.0],
    )
    out = build_report(list(load_trajectories(path)), tmp_path / "report.html")
    html = out.read_text()
    assert out.exists()
    assert "VLA Field Readiness Report" in html
    assert "Limitations" in html, "the limitations section must never be dropped"
    assert "<svg" in html


@pytest.mark.parametrize("policy_name", ["color_tracker", "oracle", "random", "scripted"])
def test_every_builtin_policy_runs(policy_name: str) -> None:
    trajectory = rollout(
        build_policy(policy_name), ReachEnv(), Identity(), 0.0, 0, "e0"
    )
    assert trajectory.length > 0
