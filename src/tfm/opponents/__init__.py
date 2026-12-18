"""Fixed (non-learning) strategies used as opponents and baselines."""

from __future__ import annotations

from typing import Any

from tfm.opponents.base import COOPERATE, DEFECT, OUTCOMES, MemoryOneStrategy, Strategy
from tfm.opponents.runner import EpisodeResult, play_episode
from tfm.opponents.strategies import (
    AlwaysCooperate,
    AlwaysDefect,
    GenerousTitForTat,
    GrimTrigger,
    RandomStrategy,
    SuspiciousTitForTat,
    TitForTat,
    TitForTwoTats,
    WinStayLoseShift,
)

STRATEGIES: dict[str, type[Strategy]] = {
    cls.name: cls
    for cls in (
        AlwaysCooperate,
        AlwaysDefect,
        RandomStrategy,
        TitForTat,
        SuspiciousTitForTat,
        GenerousTitForTat,
        TitForTwoTats,
        GrimTrigger,
        WinStayLoseShift,
    )
}


def make_strategy(name: str, **kwargs: Any) -> Strategy:
    """Create the strategy registered as ``name``.

    Example: ``make_strategy("gtft", generosity=0.2)``.
    """
    try:
        strategy_cls = STRATEGIES[name]
    except KeyError:
        raise ValueError(f"Unknown strategy {name!r}; available: {sorted(STRATEGIES)}.") from None
    return strategy_cls(**kwargs)


__all__ = [
    "COOPERATE",
    "DEFECT",
    "OUTCOMES",
    "STRATEGIES",
    "AlwaysCooperate",
    "AlwaysDefect",
    "EpisodeResult",
    "GenerousTitForTat",
    "GrimTrigger",
    "MemoryOneStrategy",
    "RandomStrategy",
    "Strategy",
    "SuspiciousTitForTat",
    "TitForTat",
    "TitForTwoTats",
    "WinStayLoseShift",
    "make_strategy",
    "play_episode",
]
