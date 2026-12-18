"""Run one episode of an environment with a set of ``Agent`` objects."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tfm.agents.base import Agent
from tfm.envs.base import MultiAgentEnv


@dataclass(frozen=True)
class EpisodeOutcome:
    """Result of ``run_episode``.

    Attributes:
        returns: Total reward of each agent.
        num_steps: Number of environment steps.
        round_actions: Executed actions of every completed round, as reported
            in ``infos[agent]["actions"]`` (empty if the game does not report them).
    """

    returns: dict[str, float]
    num_steps: int
    round_actions: list[dict[str, Any]] = field(default_factory=list)


def run_episode(
    env: MultiAgentEnv,
    agents: Mapping[str, Agent],
    seed: int | None = None,
) -> EpisodeOutcome:
    """Play one full episode of ``env``.

    Args:
        env: Any environment of this package (PettingZoo Parallel API).
        agents: One distinct ``Agent`` per seat, keyed like ``env.possible_agents``.
        seed: If given, seeds the environment and every agent (each with its
            own seed derived from it), so the episode is reproducible.
    """
    if set(agents) != set(env.possible_agents):
        raise ValueError(
            f"agents must be given for exactly {env.possible_agents}, got {sorted(agents)}."
        )
    if len({id(agent) for agent in agents.values()}) != len(agents):
        raise ValueError("Every seat needs its own Agent object (agents keep per-episode state).")

    seats = list(env.possible_agents)
    if seed is None:
        observations, infos = env.reset()
        for seat in seats:
            agents[seat].reset(None, seat)
    else:
        observations, infos = env.reset(seed=seed)
        agent_seeds = np.random.SeedSequence(seed).generate_state(len(seats))
        for seat, agent_seed in zip(seats, agent_seeds, strict=True):
            agents[seat].reset(int(agent_seed), seat)

    returns = {seat: 0.0 for seat in seats}
    round_actions: list[dict[str, Any]] = []
    num_steps = 0
    while env.agents:
        live = list(env.agents)
        actions = {seat: agents[seat].act(observations[seat], infos[seat]) for seat in live}
        observations, rewards, terminations, truncations, infos = env.step(actions)
        num_steps += 1
        for seat in live:
            returns[seat] += rewards[seat]
            done = terminations[seat] or truncations[seat]
            agents[seat].observe(
                actions[seat], rewards[seat], observations[seat], infos[seat], done
            )
        executed = infos[live[0]].get("actions")
        if executed is not None:
            round_actions.append(dict(executed))
    return EpisodeOutcome(returns=returns, num_steps=num_steps, round_actions=round_actions)
