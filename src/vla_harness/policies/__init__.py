"""Policy adapters. Every model looks the same to the evaluation runner."""

from vla_harness.policies.base import ChunkingPolicy, Policy
from vla_harness.policies.baselines import (
    RandomPolicy,
    ReplayPolicy,
    ScriptedPolicy,
)
from vla_harness.policies.color_tracker import ColorTrackerPolicy, OraclePolicy
from vla_harness.policies.registry import (
    available_policies,
    build_policy,
    register_policy,
)

__all__ = [
    "ChunkingPolicy", "ColorTrackerPolicy", "OraclePolicy", "Policy",
    "RandomPolicy", "ReplayPolicy",
    "ScriptedPolicy", "available_policies", "build_policy", "register_policy",
]
