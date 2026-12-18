"""Common interface for every agent that plays in the environments.

Learned agents (RL policies) implement ``Agent`` directly; fixed strategies are
wrapped with ``StrategyAgent``; any trained policy function can be wrapped
with ``PolicyAgent``. Evaluation code (e.g. the tournament) only uses this
interface, so learned and fixed agents can be compared on equal terms.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Agent(ABC):
    """An agent playing one seat of a multi-agent environment.

    Episode protocol (``run_episode`` in ``tfm.evaluation`` implements it)::

        agent.reset(seed, agent_id)
        observation, info = (from env.reset)
        while the episode runs:
            action = agent.act(observation, info)
            observation, reward, ..., info = (from env.step)
            agent.observe(action, reward, observation, info, done)

    ``info`` is the agent's entry of the environment's ``infos`` dict; it holds
    e.g. the executed actions of the last round and, in games with action
    masks, ``info["action_mask"]``.

    When an agent is *evaluated* (e.g. in a tournament) it should not learn;
    agents that update their policy in ``observe`` should provide a way to
    disable this.
    """

    name: str = "agent"

    def __init__(self) -> None:
        self.rng = np.random.default_rng()
        self.agent_id: str | None = None

    def reset(self, seed: int | None = None, agent_id: str | None = None) -> None:
        """Start a new episode playing as ``agent_id``; ``seed`` re-seeds ``self.rng``."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.agent_id = agent_id
        self._on_reset(seed)

    def _on_reset(self, seed: int | None) -> None:  # noqa: B027 - optional hook
        """Reset agent-specific episode state."""

    @abstractmethod
    def act(self, observation: np.ndarray, info: dict[str, Any]) -> Any:
        """Action for the current step."""

    def observe(  # noqa: B027 - optional hook
        self,
        action: Any,
        reward: float,
        observation: np.ndarray,
        info: dict[str, Any],
        done: bool,
    ) -> None:
        """Receive the outcome of the last step (default: ignore it)."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"
