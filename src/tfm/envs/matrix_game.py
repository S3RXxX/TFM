"""Generic repeated two-player matrix (bimatrix) game."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from gymnasium import spaces

from tfm.envs.base import AgentID, RepeatedGameEnv, RoundRecord

PLAYER_0 = "player_0"
PLAYER_1 = "player_1"


def symmetric_2x2_payoffs(
    reward: float, sucker: float, temptation: float, punishment: float
) -> np.ndarray:
    """Row-player payoff matrix of a symmetric 2x2 game.

    Action 0 is the "cooperative" action and action 1 the "defecting" one.
    Entry ``[i, j]`` is the row player's payoff when it plays ``i`` and the
    column player plays ``j``; the column player's matrix is the transpose.

    Args:
        reward: R, payoff for mutual cooperation (0, 0).
        sucker: S, payoff for cooperating against a defector (0, 1).
        temptation: T, payoff for defecting against a cooperator (1, 0).
        punishment: P, payoff for mutual defection (1, 1).
    """
    return np.array([[reward, sucker], [temptation, punishment]], dtype=np.float64)


class MatrixGameEnv(RepeatedGameEnv):
    """Repeated two-player game defined by a pair of payoff matrices.

    In every round both players choose an action simultaneously. If
    ``player_0`` plays ``i`` and ``player_1`` plays ``j``, they receive
    ``payoff_row[i, j]`` and ``payoff_col[i, j]`` respectively.

    Round encoding (see ``RepeatedGameEnv``): a one-hot vector over joint
    actions *from the observing agent's perspective*, at index
    ``own_action * n_opponent_actions + opponent_action``. With ``memory=1``
    and two actions per player this gives the classic 5-state observation of
    the iterated games in LOLA (Foerster et al., 2018): the "first round" flag
    plus CC, CD, DC, DD.

    Execution noise ("trembling hand"): with probability ``noise``,
    independently for each player, the executed action is replaced by a
    different action chosen uniformly at random. Rewards and observations use
    the executed actions; ``infos[agent]["intended_actions"]`` holds the
    actions submitted by the agents.

    Args:
        payoff_row: Payoff matrix of ``player_0``, shape ``(n0, n1)``.
        payoff_col: Payoff matrix of ``player_1``, shape ``(n0, n1)``.
        action_names: Optional names of each player's actions, used for
            rendering, e.g. ``(["C", "D"], ["C", "D"])``.
        num_rounds: Number of rounds per episode.
        memory: Number of past rounds included in observations.
        noise: Probability that an executed action differs from the intended one.
        render_mode: ``None`` or ``"ansi"``.
    """

    metadata = {
        "name": "matrix_game",
        "render_modes": ["ansi"],
        "is_parallelizable": True,
    }

    def __init__(
        self,
        payoff_row: Sequence[Sequence[float]] | np.ndarray,
        payoff_col: Sequence[Sequence[float]] | np.ndarray,
        action_names: tuple[Sequence[str], Sequence[str]] | None = None,
        num_rounds: int = 100,
        memory: int = 1,
        noise: float = 0.0,
        render_mode: str | None = None,
    ) -> None:
        payoff_row = np.array(payoff_row, dtype=np.float64)
        payoff_col = np.array(payoff_col, dtype=np.float64)
        if payoff_row.ndim != 2 or payoff_row.shape != payoff_col.shape:
            raise ValueError(
                "payoff_row and payoff_col must be 2-D arrays of the same shape, got "
                f"{payoff_row.shape} and {payoff_col.shape}."
            )
        if min(payoff_row.shape) < 1:
            raise ValueError("Each player needs at least one action.")
        if not (np.all(np.isfinite(payoff_row)) and np.all(np.isfinite(payoff_col))):
            raise ValueError("Payoffs must be finite.")
        if not 0.0 <= float(noise) <= 1.0:
            raise ValueError(f"noise must be in [0, 1], got {noise!r}.")

        n0, n1 = payoff_row.shape
        if action_names is None:
            action_names = ([str(i) for i in range(n0)], [str(j) for j in range(n1)])
        if len(action_names) != 2 or len(action_names[0]) != n0 or len(action_names[1]) != n1:
            raise ValueError(f"action_names must give {n0} and {n1} names for the two players.")

        payoff_row.setflags(write=False)
        payoff_col.setflags(write=False)
        self._payoff_row = payoff_row
        self._payoff_col = payoff_col
        self._num_actions = {PLAYER_0: n0, PLAYER_1: n1}
        self._action_names = {
            PLAYER_0: tuple(str(name) for name in action_names[0]),
            PLAYER_1: tuple(str(name) for name in action_names[1]),
        }
        self.noise = float(noise)
        super().__init__([PLAYER_0, PLAYER_1], num_rounds, memory, render_mode)

    # ------------------------------------------------------------ payoffs
    @property
    def payoff_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """``(payoff_row, payoff_col)``, both indexed ``[player_0 action, player_1 action]``."""
        return self._payoff_row.copy(), self._payoff_col.copy()

    def payoff_matrix(self, agent: AgentID) -> np.ndarray:
        """Payoff matrix of ``agent`` indexed ``[own action, opponent action]``."""
        if agent == PLAYER_0:
            return self._payoff_row.copy()
        if agent == PLAYER_1:
            return self._payoff_col.T.copy()
        raise KeyError(f"Unknown agent {agent!r}.")

    def payoffs(self, action_0: int, action_1: int) -> tuple[float, float]:
        """Rewards of ``(player_0, player_1)`` for one joint action."""
        return (
            float(self._payoff_row[action_0, action_1]),
            float(self._payoff_col[action_0, action_1]),
        )

    def num_actions(self, agent: AgentID) -> int:
        return self._num_actions[agent]

    def action_names(self, agent: AgentID) -> tuple[str, ...]:
        return self._action_names[agent]

    # ---------------------------------------------------------- spaces
    def _build_action_space(self, agent: AgentID) -> spaces.Discrete:
        return spaces.Discrete(self._num_actions[agent])

    def _round_bounds(self, agent: AgentID) -> tuple[np.ndarray, np.ndarray]:
        size = self._num_actions[PLAYER_0] * self._num_actions[PLAYER_1]
        return np.zeros(size), np.ones(size)

    def _encode_round(self, record: RoundRecord, agent: AgentID) -> np.ndarray:
        opponent = self.opponent_of(agent)
        own, other = record.actions[agent], record.actions[opponent]
        encoding = np.zeros(self._num_actions[PLAYER_0] * self._num_actions[PLAYER_1])
        encoding[own * self._num_actions[opponent] + other] = 1.0
        return encoding

    # ------------------------------------------------------------ dynamics
    def _apply_noise(self, agent: AgentID, action: int) -> int:
        if self.noise > 0.0 and self.np_random.random() < self.noise:
            alternatives = [a for a in range(self._num_actions[agent]) if a != action]
            if alternatives:
                return int(self.np_random.choice(alternatives))
        return action

    def _play_round(self, actions: dict[AgentID, Any]) -> RoundRecord:
        intended = {agent: int(actions[agent]) for agent in self.possible_agents}
        executed = {
            agent: self._apply_noise(agent, intended[agent]) for agent in self.possible_agents
        }
        reward_0, reward_1 = self.payoffs(executed[PLAYER_0], executed[PLAYER_1])
        return RoundRecord(
            actions=executed,
            intended_actions=intended,
            rewards={PLAYER_0: reward_0, PLAYER_1: reward_1},
        )

    def _format_action(self, agent: AgentID, action: Any) -> str:
        return self._action_names[agent][action]
