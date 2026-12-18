"""Abstract interface for fixed (non-learning) strategies in two-action repeated games."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

COOPERATE = 0
DEFECT = 1

OUTCOMES = ("CC", "CD", "DC", "DD")
"""Outcomes of a round from the strategy's own perspective: (own action, opponent action)."""


def _check_action(action: int, name: str) -> int:
    if action not in (COOPERATE, DEFECT):
        raise ValueError(
            f"{name} must be {COOPERATE} (cooperate) or {DEFECT} (defect), got {action!r}."
        )
    return int(action)


class Strategy(ABC):
    """A fixed strategy for a repeated two-action game.

    Action ``0`` is the cooperative action and ``1`` the defecting one (in the
    IPD: cooperate / defect; in Chicken: swerve / go straight).

    Usage in an episode::

        strategy.reset(seed)
        for each round:
            action = strategy.act()
            ... play the round ...
            strategy.observe(own_action, opponent_action)

    ``observe`` must receive the actions that were actually *executed*; under
    execution noise they can differ from the action returned by ``act`` (the
    environments report them in ``infos[agent]["actions"]``).

    Stochastic strategies draw from ``self.rng``; ``reset(seed)`` re-seeds it.
    Deterministic strategies never draw random numbers.
    """

    name: str = "strategy"

    def __init__(self) -> None:
        self.rng = np.random.default_rng()
        self.history: list[tuple[int, int]] = []

    def reset(self, seed: int | None = None) -> None:
        """Start a new episode. ``seed`` re-seeds the random generator if given."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.history = []
        self._on_reset()

    def act(self) -> int:
        """Action for the next round."""
        return self._act()

    def observe(self, own_action: int, opponent_action: int) -> None:
        """Record the executed actions of the round that has just been played."""
        own_action = _check_action(own_action, "own_action")
        opponent_action = _check_action(opponent_action, "opponent_action")
        self.history.append((own_action, opponent_action))
        self._on_observe(own_action, opponent_action)

    @property
    def opponent_history(self) -> list[int]:
        return [opponent for _, opponent in self.history]

    def _on_reset(self) -> None:  # noqa: B027 - optional hook
        """Reset strategy-specific state."""

    def _on_observe(self, own_action: int, opponent_action: int) -> None:  # noqa: B027
        """Update strategy-specific state after a round."""

    @abstractmethod
    def _act(self) -> int: ...

    def _cooperate_with_probability(self, probability: float) -> int:
        """Cooperate with the given probability; no random draw if it is 0 or 1."""
        if probability >= 1.0:
            return COOPERATE
        if probability <= 0.0:
            return DEFECT
        return COOPERATE if self.rng.random() < probability else DEFECT

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class MemoryOneStrategy(Strategy):
    """Strategy that depends only on the outcome of the previous round.

    It cooperates in the first round with probability ``initial`` and
    afterwards with probability ``probabilities[outcome]``, where the outcome
    of the previous round is CC, CD, DC or DD from the strategy's own
    perspective (own action first). This is the standard memory-one
    representation ``p = (p_CC, p_CD, p_DC, p_DD)`` of Nowak & Sigmund, which
    is also the policy parameterisation of the IPD in LOLA.

    Args:
        initial: Probability of cooperating in the first round.
        probabilities: Probabilities of cooperating after CC, CD, DC and DD.
    """

    name = "memory_one"

    def __init__(self, initial: float, probabilities: Sequence[float]) -> None:
        super().__init__()
        probabilities = np.array(probabilities, dtype=np.float64)
        if probabilities.shape != (4,):
            raise ValueError(
                f"probabilities must have 4 entries (CC, CD, DC, DD), got {probabilities.shape}."
            )
        values = np.append(probabilities, initial)
        if not (np.all(np.isfinite(values)) and np.all((values >= 0) & (values <= 1))):
            raise ValueError("initial and probabilities must lie in [0, 1].")
        probabilities.setflags(write=False)
        self.initial = float(initial)
        self.probabilities = probabilities

    def cooperation_probability(self) -> float:
        """Probability of cooperating in the next round."""
        if not self.history:
            return self.initial
        own, opponent = self.history[-1]
        return float(self.probabilities[2 * own + opponent])

    def _act(self) -> int:
        return self._cooperate_with_probability(self.cooperation_probability())

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(initial={self.initial:g}, "
            f"probabilities={tuple(float(p) for p in self.probabilities)})"
        )
