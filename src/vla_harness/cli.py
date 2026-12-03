"""Command line entry point.

Three subcommands:

``run``
    Execute a grid of policies against a perturbation suite.

``report``
    Build the HTML report from a results file. Separate from ``run`` so the
    analysis can be reworked without re-running a single rollout.

``plan``
    Print how many episodes a given effect size needs, and how large the grid
    will be, before any compute is spent.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vla_harness.analysis.report import build_report
from vla_harness.evaluation.environment import ReachEnv
from vla_harness.evaluation.runner import (
    GridRunner,
    RunConfig,
    build_grid,
    load_trajectories,
)
from vla_harness.metrics.success import required_episodes
from vla_harness.perturbations.suites import DEFAULT_SEVERITIES, build_suite
from vla_harness.policies.registry import available_policies, build_policy


def _add_run(subparsers) -> None:
    parser = subparsers.add_parser("run", help="execute an evaluation grid")
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["color_tracker", "oracle", "random"],
        help=f"registered policies to evaluate. Available: {available_policies()}",
    )
    parser.add_argument(
        "--suite",
        default="smoke",
        help="perturbation suite: smoke, visual, language, field, full",
    )
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument(
        "--severities",
        nargs="+",
        type=float,
        default=list(DEFAULT_SEVERITIES[1:]),
        help="severity ladder, excluding 0.0 which is always measured",
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="re-run conditions already present on disk",
    )
    parser.add_argument("--quiet", action="store_true")


def _add_report(subparsers) -> None:
    parser = subparsers.add_parser("report", help="build the HTML report")
    parser.add_argument(
        "--results", type=Path, default=Path("results/trajectories.jsonl")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/report.html")
    )


def _add_plan(subparsers) -> None:
    parser = subparsers.add_parser(
        "plan", help="size a run before spending compute on it"
    )
    parser.add_argument("--policies", nargs="+", default=["color_tracker"])
    parser.add_argument("--suite", default="full")
    parser.add_argument(
        "--severities", nargs="+", type=float, default=list(DEFAULT_SEVERITIES[1:])
    )
    parser.add_argument(
        "--expected-rate",
        type=float,
        default=0.5,
        help="prior guess at success rate, used to size the sample",
    )
    parser.add_argument(
        "--ci-width",
        type=float,
        default=0.20,
        help="target width of the 95 percent confidence interval",
    )
    parser.add_argument(
        "--seconds-per-episode",
        type=float,
        default=1.0,
        help="measured wall clock per episode, for the time estimate",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vla-harness",
        description="Measure how VLA policies degrade under field conditions.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_run(subparsers)
    _add_report(subparsers)
    _add_plan(subparsers)
    args = parser.parse_args(argv)

    if args.command == "run":
        return _cmd_run(args)
    if args.command == "report":
        return _cmd_report(args)
    if args.command == "plan":
        return _cmd_plan(args)
    parser.error(f"unknown command {args.command}")
    return 2


def _cmd_run(args) -> int:
    policies = []
    for name in args.policies:
        try:
            policies.append(build_policy(name))
        except KeyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    perturbations = build_suite(args.suite)
    runner = GridRunner(
        env_factory=ReachEnv,
        config=RunConfig(
            episodes_per_condition=args.episodes,
            max_steps=args.max_steps,
            output_dir=args.output,
            resume=not args.no_resume,
            verbose=not args.quiet,
        ),
    )
    path = runner.run(policies, perturbations, args.severities)
    print(f"\nResults: {path}")
    print(f"Next:    vla-harness report --results {path}")
    return 0


def _cmd_report(args) -> int:
    if not args.results.exists():
        print(f"error: no results at {args.results}", file=sys.stderr)
        return 2
    trajectories = list(load_trajectories(args.results))
    if not trajectories:
        print(f"error: {args.results} contains no episodes", file=sys.stderr)
        return 2

    path = build_report(
        trajectories,
        args.output,
        run_metadata={
            "results_file": str(args.results),
            "episodes": len(trajectories),
            "policies": sorted({t.policy_name for t in trajectories}),
            "perturbations": sorted({t.perturbation_name for t in trajectories}),
        },
    )
    print(f"Report: {path}")
    return 0


def _cmd_plan(args) -> int:
    perturbations = build_suite(args.suite)
    conditions = build_grid(
        [build_policy(n) for n in args.policies],
        perturbations,
        args.severities,
        task="reach",
    )
    per_condition = required_episodes(args.expected_rate, args.ci_width)
    total = len(conditions) * per_condition
    hours = total * args.seconds_per_episode / 3600.0

    print(f"Suite '{args.suite}': {len(perturbations)} perturbations")
    print(f"Policies:              {len(args.policies)}")
    print(f"Severities:            {args.severities}")
    print(f"Conditions:            {len(conditions)}")
    print()
    print(
        f"To pin a {args.expected_rate:.0%} success rate to a "
        f"{args.ci_width:.0%}-wide 95% interval you need "
        f"{per_condition} episodes per condition."
    )
    print(f"Total episodes:        {total:,}")
    print(
        f"Estimated wall clock:  {hours:.1f} h "
        f"at {args.seconds_per_episode:.2f}s per episode"
    )
    print()
    print(
        "Most published VLA tables use 10 to 20 episodes per cell. At that "
        "size a 15-point difference in success rate is usually inside the "
        "confidence interval."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
