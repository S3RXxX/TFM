"""Play a repeated matrix game between two fixed strategies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from tfm.envs.matrix_game import PLAYER_0, PLAYER_1, MatrixGameEnv
from tfm.opponents.base import Strategy


@dataclass(frozen=True)
class EpisodeResult:
    """Outcome of one episode between two strategies.

    Attributes:
        actions: Executed actions, shape ``(num_rounds, 2)``; column 0 is
            ``player_0`` and column 1 ``player_1``.
        intended_actions: Actions chosen by the strategies (differ from
            ``actions`` only under execution noise), same shape.
        rewards: Rewards per round, shape ``(num_rounds, 2)``.
    """

    actions: np.ndarray
    intended_actions: np.ndarray
    rewards: np.ndarray

    @property
    def returns(self) -> np.ndarray:
        """Total (undiscounted) reward of each player, shape ``(2,)``."""
        return self.rewards.sum(axis=0)

    @property
    def mean_rewards(self) -> np.ndarray:
        """Average reward per round of each player, shape ``(2,)``."""
        return self.rewards.mean(axis=0)

    @property
    def cooperation_rates(self) -> np.ndarray:
        """Fraction of rounds in which each player's executed action was 0 (cooperate)."""
        return (self.actions == 0).mean(axis=0)


def play_episode(
    env: MatrixGameEnv,
    strategies: Mapping[str, Strategy],
    seed: int | None = None,
) -> EpisodeResult:
    """Play one full episode of ``env`` between two fixed strategies.

    Args:
        env: A two-player matrix game with two actions per player (IPD,
            Chicken, Matching Pennies, ...).
        strategies: The strategy of each agent, ``{"player_0": ..., "player_1": ...}``.
        seed: If given, seeds the environment and both strategies (each with a
            different seed derived from it), making the episode reproducible.
    """
    if not isinstance(env, MatrixGameEnv):
        raise TypeError(f"play_episode needs a MatrixGameEnv, got {type(env).__name__}.")
    if set(strategies) != {PLAYER_0, PLAYER_1}:
        raise ValueError(f"strategies must be given for exactly {PLAYER_0} and {PLAYER_1}.")
    if any(env.num_actions(agent) != 2 for agent in (PLAYER_0, PLAYER_1)):
        raise ValueError("Fixed strategies need a game with exactly two actions per player.")
    if strategies[PLAYER_0] is strategies[PLAYER_1]:
        raise ValueError("Use two separate strategy objects: strategies keep per-episode state.")

    if seed is None:
        env.reset()
        for strategy in strategies.values():
            strategy.reset()
    else:
        env.reset(seed=seed)
        seed_0, seed_1 = np.random.SeedSequence(seed).generate_state(2)
        strategies[PLAYER_0].reset(int(seed_0))
        strategies[PLAYER_1].reset(int(seed_1))

    actions, intended, rewards = [], [], []
    while env.agents:
        chosen = {agent: strategies[agent].act() for agent in (PLAYER_0, PLAYER_1)}
        _, step_rewards, _, _, infos = env.step(chosen)
        executed = infos[PLAYER_0]["actions"]
        strategies[PLAYER_0].observe(executed[PLAYER_0], executed[PLAYER_1])
        strategies[PLAYER_1].observe(executed[PLAYER_1], executed[PLAYER_0])
        actions.append((executed[PLAYER_0], executed[PLAYER_1]))
        intended.append((chosen[PLAYER_0], chosen[PLAYER_1]))
        rewards.append((step_rewards[PLAYER_0], step_rewards[PLAYER_1]))

    return EpisodeResult(
        actions=np.array(actions, dtype=np.int64),
        intended_actions=np.array(intended, dtype=np.int64),
        rewards=np.array(rewards, dtype=np.float64),
    )
