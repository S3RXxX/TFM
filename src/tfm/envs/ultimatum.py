"""Repeated Ultimatum Game."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from gymnasium import spaces

from tfm.envs.base import AgentID, RepeatedGameEnv, RoundRecord, _is_int
from tfm.envs.matrix_game import PLAYER_0, PLAYER_1

ROLE_SCHEMES = ("fixed", "alternate", "random")


class UltimatumGameEnv(RepeatedGameEnv):
    """Repeated Ultimatum Game, played with the strategy method.

    In each round one player is the *proposer* and the other the *responder*.
    The proposer offers the responder a share of a pie of size ``pie``; if
    the responder accepts, the pie is split as proposed, otherwise both get 0.

    Both players act simultaneously (the *strategy method*, as in the
    evolutionary model of Nowak, Page & Sigmund, 2000, "Fairness versus
    reason in the Ultimatum Game"):

    * the proposer chooses an offer level ``k`` in ``{0, ..., num_levels-1}``,
      i.e. it offers ``offer_values[k] = pie * k / (num_levels - 1)``;
    * the responder chooses an acceptance threshold level ``m`` in the same
      set and accepts if and only if ``k >= m``.

    Rewards: ``(pie - offer, offer)`` for (proposer, responder) if accepted,
    ``(0, 0)`` if rejected. A threshold of 0 accepts every offer; the
    subgame-perfect prediction for selfish players is the minimal offer with
    threshold 0, while humans typically offer 40-50% and reject low offers.

    Threshold responses cover every *monotone* responder strategy (if an
    offer is accepted, so is any larger one). Non-monotone responses cannot be
    expressed, which is the standard simplification of the strategy method.

    Both players use the same action space ``Discrete(num_levels)``; the
    meaning of the action depends on the role, which the agent observes.

    Observation (see ``RepeatedGameEnv``): the context is the agent's role in
    the upcoming round as ``[is_proposer, is_responder]``. The encoding of a
    past round is::

        [was_proposer, was_responder,
         one_hot(offer_level, num_levels),
         one_hot(threshold_level, num_levels),
         accepted]

    Args:
        pie: Size of the pie to be split (> 0).
        num_levels: Number of discrete offer/threshold levels (>= 2). The
            default 11 gives offers 0%, 10%, ..., 100% of the pie.
        roles: How roles are assigned each round. ``"fixed"``: ``player_0``
            always proposes. ``"alternate"``: ``player_0`` proposes in rounds
            1, 3, 5, ... and ``player_1`` in rounds 2, 4, 6, ....
            ``"random"``: the proposer is drawn uniformly each round.
        num_rounds, memory, render_mode: see ``RepeatedGameEnv``.
    """

    metadata = {
        "name": "ultimatum_game",
        "render_modes": ["ansi"],
        "is_parallelizable": True,
    }

    def __init__(
        self,
        pie: float = 1.0,
        num_levels: int = 11,
        roles: str = "alternate",
        num_rounds: int = 100,
        memory: int = 1,
        render_mode: str | None = None,
    ) -> None:
        if not (math.isfinite(pie) and pie > 0):
            raise ValueError(f"pie must be a positive finite number, got {pie!r}.")
        if not _is_int(num_levels) or num_levels < 2:
            raise ValueError(f"num_levels must be an integer >= 2, got {num_levels!r}.")
        if roles not in ROLE_SCHEMES:
            raise ValueError(f"roles must be one of {ROLE_SCHEMES}, got {roles!r}.")
        self.pie = float(pie)
        self.num_levels = int(num_levels)
        self.roles = roles
        offer_values = np.linspace(0.0, self.pie, self.num_levels)
        offer_values.setflags(write=False)
        self.offer_values = offer_values
        self._proposer: AgentID = PLAYER_0
        super().__init__([PLAYER_0, PLAYER_1], num_rounds, memory, render_mode)

    # ------------------------------------------------------------ roles
    @property
    def proposer(self) -> AgentID:
        """Proposer of the upcoming round."""
        return self._proposer

    @property
    def responder(self) -> AgentID:
        """Responder of the upcoming round."""
        return self.opponent_of(self._proposer)

    def _select_proposer(self, round_index: int) -> AgentID:
        """Proposer of the round with 0-based index ``round_index``."""
        if self.roles == "fixed":
            return PLAYER_0
        if self.roles == "alternate":
            return self.possible_agents[round_index % 2]
        return self.possible_agents[int(self.np_random.integers(2))]

    def _on_reset(self, options: dict[str, Any] | None) -> None:
        self._proposer = self._select_proposer(0)

    def _on_round_end(self) -> None:
        # self.round rounds have been played, so the next one has index self.round.
        self._proposer = self._select_proposer(self.round)

    # ---------------------------------------------------------- spaces
    def _build_action_space(self, agent: AgentID) -> spaces.Discrete:
        return spaces.Discrete(self.num_levels)

    def _context_bounds(self, agent: AgentID) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(2), np.ones(2)

    def _encode_context(self, agent: AgentID) -> np.ndarray:
        is_proposer = float(agent == self._proposer)
        return np.array([is_proposer, 1.0 - is_proposer])

    def _round_bounds(self, agent: AgentID) -> tuple[np.ndarray, np.ndarray]:
        size = 2 + 2 * self.num_levels + 1
        return np.zeros(size), np.ones(size)

    def _encode_round(self, record: RoundRecord, agent: AgentID) -> np.ndarray:
        n = self.num_levels
        encoding = np.zeros(2 + 2 * n + 1)
        encoding[0 if record.extra["proposer"] == agent else 1] = 1.0
        encoding[2 + record.extra["offer_level"]] = 1.0
        encoding[2 + n + record.extra["threshold_level"]] = 1.0
        encoding[2 + 2 * n] = float(record.extra["accepted"])
        return encoding

    # ------------------------------------------------------------ dynamics
    def _play_round(self, actions: dict[AgentID, Any]) -> RoundRecord:
        proposer, responder = self.proposer, self.responder
        offer_level = int(actions[proposer])
        threshold_level = int(actions[responder])
        accepted = offer_level >= threshold_level
        offer = float(self.offer_values[offer_level])
        if accepted:
            rewards = {proposer: self.pie - offer, responder: offer}
        else:
            rewards = {proposer: 0.0, responder: 0.0}
        played = {agent: int(actions[agent]) for agent in self.possible_agents}
        return RoundRecord(
            actions=played,
            intended_actions=dict(played),
            rewards=rewards,
            extra={
                "proposer": proposer,
                "responder": responder,
                "offer_level": offer_level,
                "threshold_level": threshold_level,
                "offer": offer,
                "accepted": accepted,
            },
        )

    def _format_action(self, agent: AgentID, action: Any) -> str:
        record = self.last_round
        if record is not None and record.extra["proposer"] == agent:
            return f"offers {self.offer_values[action]:.3g}"
        return f"accepts >= {self.offer_values[action]:.3g}"
