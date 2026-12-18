"""Create environments by name."""

from __future__ import annotations

from typing import Any

from tfm.envs.base import MultiAgentEnv
from tfm.envs.chicken import IteratedChicken
from tfm.envs.matching_pennies import IteratedMatchingPennies
from tfm.envs.prisoners_dilemma import IteratedPrisonersDilemma
from tfm.envs.tandem import TandemGameEnv
from tfm.envs.ultimatum import SequentialUltimatumGameEnv, UltimatumGameEnv

ENVIRONMENTS: dict[str, type[MultiAgentEnv]] = {
    "ipd": IteratedPrisonersDilemma,
    "matching_pennies": IteratedMatchingPennies,
    "chicken": IteratedChicken,
    "ultimatum": UltimatumGameEnv,
    "ultimatum_sequential": SequentialUltimatumGameEnv,
    "tandem": TandemGameEnv,
}


def make(name: str, **kwargs: Any) -> MultiAgentEnv:
    """Create the environment registered as ``name`` with keyword arguments ``kwargs``.

    Example: ``make("ipd", num_rounds=50, noise=0.05)``.
    """
    try:
        env_cls = ENVIRONMENTS[name]
    except KeyError:
        raise ValueError(
            f"Unknown environment {name!r}; available: {sorted(ENVIRONMENTS)}."
        ) from None
    return env_cls(**kwargs)
