"""Wrap a policy function (e.g. a trained network) as an ``Agent``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from tfm.agents.base import Agent

PolicyFn = Callable[[np.ndarray, dict[str, Any], np.random.Generator], Any]


class PolicyAgent(Agent):
    """Agent that acts with ``policy(observation, info, rng)``.

    Use it to put any learned policy into evaluation code: e.g. a trained
    network's (greedy or sampled) action selection. ``rng`` is the agent's
    seeded generator, so stochastic policies are reproducible. The policy
    does not learn while wrapped.

    Args:
        policy: Function mapping (observation, info, rng) to an action.
        name: Display name.
    """

    def __init__(self, policy: PolicyFn, name: str = "policy") -> None:
        super().__init__()
        if not callable(policy):
            raise TypeError("policy must be callable.")
        self.policy = policy
        self.name = name

    def act(self, observation: np.ndarray, info: dict[str, Any]) -> Any:
        return self.policy(observation, info, self.rng)
