"""Tandem game (Letcher et al., 2019)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from gymnasium import spaces

from tfm.envs.base import AgentID, RepeatedGameEnv, RoundRecord
from tfm.envs.matrix_game import PLAYER_0, PLAYER_1


def tandem_losses(x, y):
    """Losses ``(L1, L2)`` of the tandem game for actions ``x`` and ``y``.

    ``L1(x, y) = (x + y)^2 - 2x`` and ``L2(x, y) = (x + y)^2 - 2y``.
    Works elementwise on NumPy arrays.
    """
    total = (x + y) ** 2
    return total - 2 * x, total - 2 * y


def tandem_gradients(x, y):
    """Each player's gradient with respect to its own action.

    Returns ``(dL1/dx, dL2/dy) = (2(x + y) - 2, 2(x + y) - 2)``. Both vanish
    exactly on the line ``x + y = 1``, the game's stable fixed points.
    """
    grad = 2 * (x + y) - 2
    return grad, grad


class TandemGameEnv(RepeatedGameEnv):
    """The tandem game, a two-player differentiable game with continuous actions.

    Introduced by Letcher et al. (2019), "Stable Opponent Shaping in
    Differentiable Games", as the first explicit game where LOLA agents
    behave "arrogantly" and fail to converge to fixed points. It is also a
    benchmark in COLA (Willi et al., 2022). The two players pick real numbers
    ``x`` and ``y`` and incur losses::

        L1(x, y) = (x + y)^2 - 2x
        L2(x, y) = (x + y)^2 - 2y

    The stable fixed points are the line ``x + y = 1``; every point on it is a
    Nash equilibrium, since each player's best response is ``1 - (other)``.
    The symmetric one, ``x = y = 1/2``, gives each player loss 0. Letcher et
    al. show that LOLA does not preserve these fixed points (its fixed points
    satisfy ``x + y = (1 - 2a) / (1 - 4a)`` for look-ahead rate ``a``) and
    converges to Pareto-dominated outcomes.

    This environment exposes the game in the same Parallel API as the other
    games, with reward ``-L_i`` (RL agents maximise reward, while the papers
    minimise losses). Methods that need exact gradients (LOLA, SOS, COLA on
    the differentiable game) should use ``tandem_losses`` and
    ``tandem_gradients`` directly.

    The default ``num_rounds=1`` is the one-shot game of the papers; more
    rounds give a repeated version in which agents observe the previous
    actions. Actions are arrays of shape ``(1,)``; Python or NumPy scalars are
    also accepted.

    Observation (see ``RepeatedGameEnv``): a past round is encoded as
    ``[own_action, opponent_action]``.

    Args:
        action_bound: Actions must lie in ``[-action_bound, action_bound]``.
            The default ``inf`` leaves them unbounded, as in the papers.
        num_rounds, memory, render_mode: see ``RepeatedGameEnv``.
    """

    metadata = {
        "name": "tandem_game",
        "render_modes": ["ansi"],
        "is_parallelizable": True,
    }

    _obs_dtype = np.float64

    def __init__(
        self,
        action_bound: float = math.inf,
        num_rounds: int = 1,
        memory: int = 1,
        render_mode: str | None = None,
    ) -> None:
        if math.isnan(action_bound) or action_bound <= 0:
            raise ValueError(f"action_bound must be positive, got {action_bound!r}.")
        self.action_bound = float(action_bound)
        super().__init__([PLAYER_0, PLAYER_1], num_rounds, memory, render_mode)

    @staticmethod
    def losses(x, y):
        """See ``tandem_losses``."""
        return tandem_losses(x, y)

    @staticmethod
    def gradients(x, y):
        """See ``tandem_gradients``."""
        return tandem_gradients(x, y)

    # ---------------------------------------------------------- spaces
    def _build_action_space(self, agent: AgentID) -> spaces.Box:
        bound = self.action_bound
        return spaces.Box(low=-bound, high=bound, shape=(1,), dtype=np.float64)

    def _round_bounds(self, agent: AgentID) -> tuple[np.ndarray, np.ndarray]:
        return np.full(2, -self.action_bound), np.full(2, self.action_bound)

    def _encode_round(self, record: RoundRecord, agent: AgentID) -> np.ndarray:
        opponent = self.opponent_of(agent)
        return np.array([record.actions[agent][0], record.actions[opponent][0]])

    # ------------------------------------------------------------ dynamics
    def _preprocess_action(self, agent: AgentID, action: Any) -> Any:
        try:
            array = np.array(action, dtype=np.float64)  # copy: history must not alias
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid action {action!r} for {agent}; expected a real number."
            ) from None
        return array.reshape(1) if array.size == 1 else array

    def _play_round(self, actions: dict[AgentID, Any]) -> RoundRecord:
        x = float(actions[PLAYER_0][0])
        y = float(actions[PLAYER_1][0])
        loss_0, loss_1 = tandem_losses(x, y)
        played = {agent: actions[agent].copy() for agent in self.possible_agents}
        return RoundRecord(
            actions=played,
            intended_actions={agent: a.copy() for agent, a in played.items()},
            rewards={PLAYER_0: 0.0 - loss_0, PLAYER_1: 0.0 - loss_1},  # avoid -0.0
            extra={"losses": {PLAYER_0: loss_0, PLAYER_1: loss_1}},
        )

    def _format_action(self, agent: AgentID, action: Any) -> str:
        return f"{action[0]:.4g}"
