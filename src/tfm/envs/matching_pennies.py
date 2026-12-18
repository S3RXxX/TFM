"""Iterated Matching Pennies (IMP)."""

from __future__ import annotations

import math

import numpy as np

from tfm.envs.matrix_game import MatrixGameEnv

HEADS = 0
TAILS = 1


class IteratedMatchingPennies(MatrixGameEnv):
    """Iterated Matching Pennies, a zero-sum game.

    Actions: ``0`` = heads (H), ``1`` = tails (T). ``player_0`` is the
    *matcher*: it wins ``stake`` when both coins show the same face and loses
    ``stake`` otherwise. ``player_1`` is the *mismatcher* and receives the
    opposite payoff. Payoffs of ``player_0``::

                  H        T
            H  ( +stake, -stake )
            T  ( -stake, +stake )

    The unique Nash equilibrium of the stage game is for both players to play
    each face with probability 1/2. LOLA (Foerster et al., 2018) uses this
    game with ``stake=1``.

    Args:
        stake: Amount won by the winner and lost by the loser (> 0).
        num_rounds, memory, noise, render_mode: see ``MatrixGameEnv``.
    """

    metadata = {
        "name": "iterated_matching_pennies",
        "render_modes": ["ansi"],
        "is_parallelizable": True,
    }

    def __init__(
        self,
        stake: float = 1.0,
        num_rounds: int = 100,
        memory: int = 1,
        noise: float = 0.0,
        render_mode: str | None = None,
    ) -> None:
        if not (math.isfinite(stake) and stake > 0):
            raise ValueError(f"stake must be a positive finite number, got {stake!r}.")
        self.stake = float(stake)

        matcher = self.stake * np.array([[1.0, -1.0], [-1.0, 1.0]])
        super().__init__(
            payoff_row=matcher,
            payoff_col=-matcher,
            action_names=(("H", "T"), ("H", "T")),
            num_rounds=num_rounds,
            memory=memory,
            noise=noise,
            render_mode=render_mode,
        )
