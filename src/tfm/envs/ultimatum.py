"""Repeated Ultimatum Game, in two versions.

* ``UltimatumGameEnv``: strategy method, one step per round (both players act
  simultaneously; the responder commits to an acceptance threshold).
* ``SequentialUltimatumGameEnv``: two steps per round (the responder sees the
  offer and then accepts or rejects it).

In each round one player is the *proposer* and the other the *responder*. The
proposer offers the responder a share of a pie of size ``pie``; if the
responder accepts, the pie is split as proposed, otherwise both get 0. The
subgame-perfect prediction for selfish players is the minimal offer, always
accepted, while humans typically offer 40-50% and reject low offers.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from typing import Any

import numpy as np
from gymnasium import spaces

from tfm.envs.base import AgentID, RepeatedGameEnv, RoundRecord, _is_int
from tfm.envs.matrix_game import PLAYER_0, PLAYER_1

ROLE_SCHEMES = ("fixed", "alternate", "random")

# Actions in the sequential game.
WAIT = 0  # the player that does not move in the current step must play 0
REJECT = 0
ACCEPT = 1

PROPOSE_PHASE = "propose"
RESPOND_PHASE = "respond"


class _UltimatumBase(RepeatedGameEnv):
    """Shared logic of both versions: pie, discrete offers and role assignment.

    Args:
        pie: Size of the pie to be split (> 0).
        num_levels: Number of discrete offer levels (>= 2). Offer level ``k``
            gives the responder ``offer_values[k] = pie * k / (num_levels - 1)``.
            The default 11 gives offers of 0%, 10%, ..., 100% of the pie.
        roles: How roles are assigned each round. ``"fixed"``: ``player_0``
            always proposes. ``"alternate"``: ``player_0`` proposes in rounds
            1, 3, 5, ... and ``player_1`` in rounds 2, 4, 6, ....
            ``"random"``: the proposer is drawn uniformly each round.
        num_rounds, memory, render_mode: see ``RepeatedGameEnv``.
    """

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
        """Proposer of the current (or upcoming) round."""
        return self._proposer

    @property
    def responder(self) -> AgentID:
        """Responder of the current (or upcoming) round."""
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

    def _role_vector(self, agent: AgentID) -> np.ndarray:
        """``[is_proposer, is_responder]`` for the current round."""
        is_proposer = float(agent == self._proposer)
        return np.array([is_proposer, 1.0 - is_proposer])

    def _split(self, offer_level: int, accepted: bool) -> tuple[dict[AgentID, float], float]:
        """Rewards of a completed round and the offered amount."""
        offer = float(self.offer_values[offer_level])
        if accepted:
            rewards = {self.proposer: self.pie - offer, self.responder: offer}
        else:
            rewards = {self.proposer: 0.0, self.responder: 0.0}
        return rewards, offer

    # ---------------------------------------------------------- spaces
    def _build_action_space(self, agent: AgentID) -> spaces.Discrete:
        return spaces.Discrete(self.num_levels)

    @abstractmethod
    def _round_size(self) -> int:
        """Length of the encoding of a past round."""

    def _round_bounds(self, agent: AgentID) -> tuple[np.ndarray, np.ndarray]:
        size = self._round_size()
        return np.zeros(size), np.ones(size)


class UltimatumGameEnv(_UltimatumBase):
    """Repeated Ultimatum Game, played with the strategy method (one step per round).

    Both players act simultaneously, as in the evolutionary model of Nowak,
    Page & Sigmund (2000), "Fairness versus reason in the Ultimatum Game":

    * the proposer chooses an offer level ``k`` in ``{0, ..., num_levels-1}``;
    * the responder chooses an acceptance threshold level ``m`` in the same
      set and accepts if and only if ``k >= m``.

    Rewards: ``(pie - offer, offer)`` for (proposer, responder) if accepted,
    ``(0, 0)`` if rejected. A threshold of 0 accepts every offer.

    Threshold responses cover every *monotone* responder strategy (if an
    offer is accepted, so is any larger one). Non-monotone responses cannot be
    expressed; use ``SequentialUltimatumGameEnv`` for a responder that reacts
    to the actual offer.

    Both players use the action space ``Discrete(num_levels)``; the meaning of
    the action depends on the role, which the agent observes.

    Observation (see ``RepeatedGameEnv``): the context is the agent's role in
    the upcoming round as ``[is_proposer, is_responder]``. The encoding of a
    past round is::

        [was_proposer, was_responder,
         one_hot(offer_level, num_levels),
         one_hot(threshold_level, num_levels),
         accepted]

    Args: see ``_UltimatumBase``.
    """

    metadata = {
        "name": "ultimatum_game",
        "render_modes": ["ansi"],
        "is_parallelizable": True,
    }

    def _context_bounds(self, agent: AgentID) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(2), np.ones(2)

    def _encode_context(self, agent: AgentID) -> np.ndarray:
        return self._role_vector(agent)

    def _round_size(self) -> int:
        return 2 + 2 * self.num_levels + 1

    def _encode_round(self, record: RoundRecord, agent: AgentID) -> np.ndarray:
        n = self.num_levels
        encoding = np.zeros(self._round_size())
        encoding[0 if record.extra["proposer"] == agent else 1] = 1.0
        encoding[2 + record.extra["offer_level"]] = 1.0
        encoding[2 + n + record.extra["threshold_level"]] = 1.0
        encoding[2 + 2 * n] = float(record.extra["accepted"])
        return encoding

    def _play_round(self, actions: dict[AgentID, Any]) -> RoundRecord:
        proposer, responder = self.proposer, self.responder
        offer_level = int(actions[proposer])
        threshold_level = int(actions[responder])
        accepted = offer_level >= threshold_level
        rewards, offer = self._split(offer_level, accepted)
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


class SequentialUltimatumGameEnv(_UltimatumBase):
    """Repeated Ultimatum Game with two steps per round.

    1. *Propose step*: the proposer chooses an offer level ``k`` in
       ``{0, ..., num_levels-1}``; the responder must play ``WAIT`` (0).
    2. *Respond step*: the responder, who now observes the offer, plays
       ``ACCEPT`` (1) or ``REJECT`` (0); the proposer must play ``WAIT`` (0).

    Rewards: 0 after the propose step; after the respond step
    ``(pie - offer, offer)`` for (proposer, responder) if accepted and
    ``(0, 0)`` if rejected. An episode lasts ``2 * num_rounds`` steps
    (``stages_per_round = 2``); ``infos[agent]["round"]`` counts completed rounds.

    The PettingZoo Parallel API requires every live agent to act at every
    step, so both agents share the action space ``Discrete(num_levels)`` and
    ``infos[agent]["action_mask"]`` (an ``int8`` array) marks the allowed
    actions: all offer levels for the proposer in the propose step, ``{0, 1}``
    for the responder in the respond step, and only ``WAIT`` for the player
    that does not move. ``step`` raises ``ValueError`` on a masked action.
    ``infos[agent]["phase"]`` is ``"propose"`` or ``"respond"``.

    Observation (see ``RepeatedGameEnv``). Context::

        [is_proposer, is_responder,
         is_propose_step, is_respond_step,
         one_hot(current_offer_level, num_levels)]   # zeros in the propose step

    Encoding of a past round::

        [was_proposer, was_responder, one_hot(offer_level, num_levels), accepted]

    Args: see ``_UltimatumBase``.
    """

    metadata = {
        "name": "sequential_ultimatum_game",
        "render_modes": ["ansi"],
        "is_parallelizable": True,
    }

    stages_per_round = 2

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._phase = PROPOSE_PHASE
        self._pending_offer: int | None = None
        super().__init__(*args, **kwargs)

    @property
    def phase(self) -> str:
        """``"propose"`` or ``"respond"``: which step of the round comes next."""
        return self._phase

    @property
    def pending_offer_level(self) -> int | None:
        """Offer level waiting for a response (None in the propose step)."""
        return self._pending_offer

    # ------------------------------------------------------- masks/info
    def _action_mask(self, agent: AgentID) -> np.ndarray:
        mask = np.zeros(self.num_levels, dtype=np.int8)
        if self._phase == PROPOSE_PHASE and agent == self.proposer:
            mask[:] = 1
        elif self._phase == RESPOND_PHASE and agent == self.responder:
            mask[[REJECT, ACCEPT]] = 1
        else:
            mask[WAIT] = 1
        return mask

    def _agent_info(self, agent: AgentID) -> dict[str, Any]:
        return {**super()._agent_info(agent), "phase": self._phase}

    # ---------------------------------------------------------- spaces
    def _context_bounds(self, agent: AgentID) -> tuple[np.ndarray, np.ndarray]:
        size = 4 + self.num_levels
        return np.zeros(size), np.ones(size)

    def _encode_context(self, agent: AgentID) -> np.ndarray:
        context = np.zeros(4 + self.num_levels)
        context[:2] = self._role_vector(agent)
        context[2 if self._phase == PROPOSE_PHASE else 3] = 1.0
        if self._pending_offer is not None:
            context[4 + self._pending_offer] = 1.0
        return context

    def _round_size(self) -> int:
        return 2 + self.num_levels + 1

    def _encode_round(self, record: RoundRecord, agent: AgentID) -> np.ndarray:
        encoding = np.zeros(self._round_size())
        encoding[0 if record.extra["proposer"] == agent else 1] = 1.0
        encoding[2 + record.extra["offer_level"]] = 1.0
        encoding[2 + self.num_levels] = float(record.extra["accepted"])
        return encoding

    # ------------------------------------------------------------ dynamics
    def _on_reset(self, options: dict[str, Any] | None) -> None:
        super()._on_reset(options)
        self._phase = PROPOSE_PHASE
        self._pending_offer = None

    def _on_round_end(self) -> None:
        super()._on_round_end()
        self._phase = PROPOSE_PHASE
        self._pending_offer = None

    def _play_round(self, actions: dict[AgentID, Any]) -> RoundRecord | None:
        proposer, responder = self.proposer, self.responder
        if self._phase == PROPOSE_PHASE:
            self._pending_offer = int(actions[proposer])
            self._phase = RESPOND_PHASE
            return None

        offer_level = self._pending_offer
        response = int(actions[responder])
        accepted = response == ACCEPT
        rewards, offer = self._split(offer_level, accepted)
        played = {proposer: offer_level, responder: response}
        return RoundRecord(
            actions=played,
            intended_actions=dict(played),
            rewards=rewards,
            extra={
                "proposer": proposer,
                "responder": responder,
                "offer_level": offer_level,
                "offer": offer,
                "accepted": accepted,
            },
        )

    def _format_action(self, agent: AgentID, action: Any) -> str:
        record = self.last_round
        if record is not None and record.extra["proposer"] == agent:
            return f"offers {self.offer_values[action]:.3g}"
        return "accepts" if action == ACCEPT else "rejects"

    def _render_ansi(self) -> str:
        if self._phase == RESPOND_PHASE:
            return (
                f"Round {self.round + 1}/{self.num_rounds}: {self.proposer} offers "
                f"{self.offer_values[self._pending_offer]:.3g}; waiting for {self.responder}."
            )
        return super()._render_ansi()
