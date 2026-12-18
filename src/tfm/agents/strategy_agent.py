"""Wrap a fixed strategy (TFT, Grim Trigger, ...) as an ``Agent``."""

from __future__ import annotations

from typing import Any

import numpy as np

from tfm.agents.base import Agent
from tfm.opponents.base import Strategy


class StrategyAgent(Agent):
    """Agent that plays a fixed ``Strategy`` in a two-action matrix game.

    The strategy chooses actions from the interaction history, not from the
    observation. After every step it is told the *executed* actions, read
    from ``info["actions"]`` (so it reacts correctly under execution noise).

    Args:
        strategy: The strategy to play. It keeps per-episode state, so every
            seat needs its own ``StrategyAgent`` with its own strategy object.
        name: Display name (default: the strategy's name).
    """

    def __init__(self, strategy: Strategy, name: str | None = None) -> None:
        super().__init__()
        if not isinstance(strategy, Strategy):
            raise TypeError(f"Expected a Strategy, got {type(strategy).__name__}.")
        self.strategy = strategy
        self.name = name if name is not None else strategy.name

    def _on_reset(self, seed: int | None) -> None:
        self.strategy.reset(seed)

    def act(self, observation: np.ndarray, info: dict[str, Any]) -> int:
        return self.strategy.act()

    def observe(
        self,
        action: Any,
        reward: float,
        observation: np.ndarray,
        info: dict[str, Any],
        done: bool,
    ) -> None:
        executed = info.get("actions")
        if executed is None:
            raise ValueError(
                "StrategyAgent needs info['actions'] after every step "
                "(fixed strategies only work in matrix games)."
            )
        opponents = [agent for agent in executed if agent != self.agent_id]
        if self.agent_id not in executed or len(opponents) != 1:
            raise ValueError(f"Cannot find own ({self.agent_id!r}) and opponent actions in info.")
        self.strategy.observe(executed[self.agent_id], executed[opponents[0]])
