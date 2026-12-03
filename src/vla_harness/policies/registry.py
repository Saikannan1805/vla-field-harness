"""Policy registry so configs can name a policy without importing it.

Model adapters pull in heavy optional dependencies. Registering by name keeps
``torch`` and ``transformers`` out of the import path for anyone who only wants
to re-analyze results or run the test suite.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

from vla_harness.policies.base import Policy

_REGISTRY: dict[str, Callable[..., Policy]] = {}


def register_policy(name: str) -> Callable[[type[Policy]], type[Policy]]:
    """Class decorator that registers a policy under ``name``.

    Raises:
        ValueError: If the name is already taken. Silent overwrites make it
            impossible to tell which adapter produced a result.
    """

    def decorator(cls: type[Policy]) -> type[Policy]:
        key = name.lower()
        if key in _REGISTRY:
            raise ValueError(f"Policy '{name}' is already registered")
        _REGISTRY[key] = cls
        return cls

    return decorator


def build_policy(name: str, **kwargs: Any) -> Policy:
    """Instantiate a registered policy.

    Adapters for real checkpoints are imported lazily on first use so that a
    missing GPU dependency only fails when that adapter is actually requested.

    Raises:
        KeyError: If no policy is registered under ``name``.
    """
    key = name.lower()
    if key not in _REGISTRY:
        _load_optional_adapters()
    if key not in _REGISTRY:
        raise KeyError(
            f"Unknown policy '{name}'. Registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[key](**kwargs)


def available_policies() -> list[str]:
    """Names that :func:`build_policy` can currently construct."""
    _load_optional_adapters()
    return sorted(_REGISTRY)


def _load_optional_adapters() -> None:
    """Import adapters whose dependencies may not be installed.

    Import errors are swallowed on purpose. A machine without ``torch`` should
    still be able to run the harness with the built-in policies, and the error
    the user sees should be about the specific model they asked for.
    """
    with contextlib.suppress(ImportError):  # pragma: no cover
        import vla_harness.policies.huggingface_vla  # noqa: F401
