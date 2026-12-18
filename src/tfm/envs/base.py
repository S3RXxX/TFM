"""Abstract base classes for the multi-agent environments.

All environments follow the PettingZoo *Parallel* API, the multi-agent
analogue of the Gymnasium API: every live agent acts simultaneously, and
``reset`` / ``step`` return dictionaries keyed by agent name::

    obs, infos = env.reset(seed=0)
    while env.agents:
        actions = {agent: policy(obs[agent]) for agent in env.agents}
        obs, rewards, terminations, truncations, infos = env.step(actions)

Class hierarchy
---------------
``MultiAgentEnv``
    API plumbing shared by every environment: agent bookkeeping, spaces,
    seeding and action validation.
``RepeatedGameEnv``
    A stage game played for a fixed number of rounds. It keeps the full
    interaction history and builds observations from the last ``memory``
    rounds, so concrete games only describe a single round.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from gymnasium import logger, spaces
from gymnasium.utils import seeding
from pettingzoo import ParallelEnv

AgentID = str


def _is_int(value: Any) -> bool:
    """Return True for Python/NumPy integers, excluding booleans."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


class MultiAgentEnv(ParallelEnv[AgentID, np.ndarray, Any], ABC):
    """Base class implementing the PettingZoo Parallel API.

    Subclasses must set every attribute needed by ``_build_observation_space``
    and ``_build_action_space`` *before* calling ``super().__init__``, because
    the spaces are built here, once, and then reused (the API requires
    ``observation_space(agent)`` to always return the same object).
    """

    metadata: dict[str, Any] = {
        "name": "multi_agent_env",
        "render_modes": ["ansi"],
        "is_parallelizable": True,
    }

    def __init__(self, possible_agents: list[AgentID], render_mode: str | None = None) -> None:
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode {render_mode!r}; "
                f"expected None or one of {self.metadata['render_modes']}."
            )
        if len(possible_agents) == 0:
            raise ValueError("possible_agents must not be empty.")
        if len(set(possible_agents)) != len(possible_agents):
            raise ValueError(f"Agent names must be unique, got {possible_agents}.")

        self.render_mode = render_mode
        self.possible_agents: list[AgentID] = list(possible_agents)
        self.agents: list[AgentID] = []
        self.observation_spaces = {a: self._build_observation_space(a) for a in possible_agents}
        self.action_spaces = {a: self._build_action_space(a) for a in possible_agents}
        self.np_random, self.np_random_seed = seeding.np_random()

    # ------------------------------------------------------------------ API
    def observation_space(self, agent: AgentID) -> spaces.Space:
        return self.observation_spaces[agent]

    def action_space(self, agent: AgentID) -> spaces.Space:
        return self.action_spaces[agent]

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[AgentID, np.ndarray], dict[AgentID, dict[str, Any]]]:
        """Start a new episode.

        As in Gymnasium, passing ``seed`` re-seeds the environment's random
        number generator; ``seed=None`` keeps the current generator.
        """
        if seed is not None:
            self.np_random, self.np_random_seed = seeding.np_random(seed)
        self.agents = list(self.possible_agents)
        return self._reset(options)

    def step(self, actions: dict[AgentID, Any]):
        """Advance the environment by one step; every live agent must act."""
        if not self.agents:
            raise RuntimeError("step() called on a finished episode; call reset() first.")
        missing = set(self.agents) - set(actions)
        if missing:
            raise ValueError(f"Missing actions for agents {sorted(missing)}.")
        unexpected = set(actions) - set(self.agents)
        if unexpected:
            raise ValueError(f"Actions given for agents that are not live: {sorted(unexpected)}.")

        processed: dict[AgentID, Any] = {}
        for agent in self.agents:
            action = self._preprocess_action(agent, actions[agent])
            space = self.action_spaces[agent]
            if not space.contains(action):
                raise ValueError(
                    f"Invalid action {actions[agent]!r} for {agent}; expected {space}."
                )
            mask = self._action_mask(agent)
            if mask is not None and not mask[action]:
                raise ValueError(
                    f"Action {actions[agent]!r} of {agent} is not allowed now; "
                    f"allowed actions: {np.flatnonzero(mask).tolist()}."
                )
            processed[agent] = action
        return self._step(processed)

    def render(self) -> str | None:
        if self.render_mode is None:
            logger.warn("render() called without a render_mode; pass render_mode='ansi'.")
            return None
        return self._render_ansi()

    # ------------------------------------------------------------ hooks
    def _preprocess_action(self, agent: AgentID, action: Any) -> Any:
        """Convert a submitted action to its canonical form (default: unchanged)."""
        return action

    def _action_mask(self, agent: AgentID) -> np.ndarray | None:
        """Actions currently allowed for ``agent`` (``int8`` array), or None if all are.

        Only meaningful for ``Discrete`` action spaces. ``step`` rejects masked
        actions; environments that use masks report them in
        ``infos[agent]["action_mask"]``.
        """
        return None

    @abstractmethod
    def _build_observation_space(self, agent: AgentID) -> spaces.Space: ...

    @abstractmethod
    def _build_action_space(self, agent: AgentID) -> spaces.Space: ...

    @abstractmethod
    def _reset(self, options: dict[str, Any] | None): ...

    @abstractmethod
    def _step(self, actions: dict[AgentID, Any]): ...

    @abstractmethod
    def _render_ansi(self) -> str: ...


@dataclass(frozen=True)
class RoundRecord:
    """Outcome of one round (one play of the stage game).

    Attributes:
        actions: Actions actually executed, keyed by agent.
        intended_actions: Actions submitted by the agents. They differ from
            ``actions`` only when the game adds execution noise.
        rewards: Reward obtained by each agent in this round.
        extra: Game-specific information (e.g. roles in the ultimatum game).
    """

    actions: dict[AgentID, Any]
    intended_actions: dict[AgentID, Any]
    rewards: dict[AgentID, float]
    extra: dict[str, Any] = field(default_factory=dict)


class RepeatedGameEnv(MultiAgentEnv):
    """A stage game repeated for ``num_rounds`` rounds.

    Observation of agent ``i`` (a flat ``Box`` vector)::

        [context_i, slot_1, slot_2, ..., slot_memory]

    ``context_i`` describes the upcoming round (e.g. the agent's role; empty
    for most games). ``slot_k`` describes the k-th most recent round
    (``slot_1`` is the last round played) and equals ``[0, encoding]``, where
    ``encoding`` is the game-specific encoding of that round *from agent i's
    perspective*. If fewer than ``k`` rounds have been played the slot is
    ``[1, 0, ..., 0]``: the leading flag marks "no such round yet".

    With ``memory=0`` the agent observes only the context, which gives a
    memoryless baseline.

    Episodes end by truncation after ``num_rounds`` rounds: the stage game has
    no terminal state, the horizon is a time limit. ``terminations`` is
    therefore always False. The complete history of the episode is kept in
    ``self.history`` for analysis.

    Multi-stage rounds: a round may take several environment steps (e.g. a
    proposal followed by a response). ``_play_round`` then returns None while
    the round is still in progress; such intermediate steps give reward 0 and
    add nothing to the history. ``stages_per_round`` is the number of steps
    per round, so an episode lasts ``num_rounds * stages_per_round`` steps.
    """

    _obs_dtype: type = np.float32
    stages_per_round: int = 1

    def __init__(
        self,
        possible_agents: list[AgentID],
        num_rounds: int,
        memory: int,
        render_mode: str | None = None,
    ) -> None:
        if not _is_int(num_rounds) or num_rounds < 1:
            raise ValueError(f"num_rounds must be a positive integer, got {num_rounds!r}.")
        if not _is_int(memory) or memory < 0:
            raise ValueError(f"memory must be a non-negative integer, got {memory!r}.")
        self.num_rounds = int(num_rounds)
        self.memory = int(memory)
        self.round = 0
        self.history: list[RoundRecord] = []
        super().__init__(possible_agents, render_mode)

    # -------------------------------------------------- game-specific hooks
    @abstractmethod
    def _play_round(self, actions: dict[AgentID, Any]) -> RoundRecord | None:
        """Play one step with the given (validated) actions.

        Return the record of the round once it is complete, or None if the
        round continues (multi-stage rounds only).
        """

    @abstractmethod
    def _round_bounds(self, agent: AgentID) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper bounds of the round encoding for ``agent``."""

    @abstractmethod
    def _encode_round(self, record: RoundRecord, agent: AgentID) -> np.ndarray:
        """Encode a played round from the perspective of ``agent``."""

    def _context_bounds(self, agent: AgentID) -> tuple[np.ndarray, np.ndarray]:
        """Bounds of the context vector (default: empty context)."""
        return np.zeros(0), np.zeros(0)

    def _encode_context(self, agent: AgentID) -> np.ndarray:
        """Information about the upcoming round (default: empty)."""
        return np.zeros(0)

    def _on_reset(self, options: dict[str, Any] | None) -> None:
        """Reset game-specific state; called after the history is cleared."""

    def _on_round_end(self) -> None:
        """Update game-specific state after a round has been recorded."""

    def _agent_info(self, agent: AgentID) -> dict[str, Any]:
        """Extra entries for ``infos[agent]`` after reset and after every step."""
        mask = self._action_mask(agent)
        return {} if mask is None else {"action_mask": mask.copy()}

    def _format_action(self, agent: AgentID, action: Any) -> str:
        return str(action)

    # ------------------------------------------------------------ helpers
    def opponent_of(self, agent: AgentID) -> AgentID:
        """The other agent in a two-player game."""
        if len(self.possible_agents) != 2:
            raise ValueError("opponent_of() is only defined for two-player games.")
        index = self.possible_agents.index(agent)
        return self.possible_agents[1 - index]

    @property
    def last_round(self) -> RoundRecord | None:
        return self.history[-1] if self.history else None

    def _build_observation_space(self, agent: AgentID) -> spaces.Box:
        context_low, context_high = self._context_bounds(agent)
        round_low, round_high = self._round_bounds(agent)
        slot_low = np.concatenate([[0.0], round_low])
        slot_high = np.concatenate([[1.0], round_high])
        low = np.concatenate([context_low] + [slot_low] * self.memory)
        high = np.concatenate([context_high] + [slot_high] * self.memory)
        return spaces.Box(
            low=low.astype(self._obs_dtype),
            high=high.astype(self._obs_dtype),
            dtype=self._obs_dtype,
        )

    def _observe(self, agent: AgentID) -> np.ndarray:
        round_size = np.asarray(self._round_bounds(agent)[0]).size
        parts = [np.asarray(self._encode_context(agent), dtype=np.float64)]
        recent = self.history[-1 : -self.memory - 1 : -1] if self.memory > 0 else []
        for k in range(self.memory):
            if k < len(recent):
                parts.append(np.zeros(1))
                parts.append(np.asarray(self._encode_round(recent[k], agent), dtype=np.float64))
            else:
                parts.append(np.ones(1))
                parts.append(np.zeros(round_size))
        return np.concatenate(parts).astype(self._obs_dtype)

    # ----------------------------------------------------- MultiAgentEnv
    def _reset(self, options: dict[str, Any] | None):
        self.round = 0
        self.history = []
        self._on_reset(options)
        observations = {agent: self._observe(agent) for agent in self.agents}
        infos = {agent: {"round": 0, **self._agent_info(agent)} for agent in self.agents}
        return observations, infos

    def _step(self, actions: dict[AgentID, Any]):
        record = self._play_round(actions)
        if record is None:  # the round continues: intermediate step of a multi-stage round
            observations = {agent: self._observe(agent) for agent in self.agents}
            rewards = {agent: 0.0 for agent in self.agents}
            terminations = {agent: False for agent in self.agents}
            truncations = {agent: False for agent in self.agents}
            infos = {
                agent: {"round": self.round, **self._agent_info(agent)} for agent in self.agents
            }
            return observations, rewards, terminations, truncations, infos

        self.history.append(record)
        self.round += 1
        self._on_round_end()

        truncated = self.round >= self.num_rounds
        observations = {agent: self._observe(agent) for agent in self.agents}
        rewards = {agent: float(record.rewards[agent]) for agent in self.agents}
        terminations = {agent: False for agent in self.agents}
        truncations = {agent: truncated for agent in self.agents}
        infos = {
            agent: {
                "round": self.round,
                "actions": dict(record.actions),
                "intended_actions": dict(record.intended_actions),
                **record.extra,
                **self._agent_info(agent),
            }
            for agent in self.agents
        }
        if truncated:
            self.agents = []
        return observations, rewards, terminations, truncations, infos

    def _render_ansi(self) -> str:
        record = self.last_round
        if record is None:
            return f"Round 0/{self.num_rounds}: no rounds played yet."
        parts = [
            f"{agent}: {self._format_action(agent, record.actions[agent])} "
            f"(reward {record.rewards[agent]:.3g})"
            for agent in self.possible_agents
        ]
        return f"Round {self.round}/{self.num_rounds}: " + ", ".join(parts)
