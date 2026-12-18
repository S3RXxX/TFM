"""Iterated Prisoner's Dilemma (IPD)."""

from __future__ import annotations

from tfm.envs.matrix_game import MatrixGameEnv, symmetric_2x2_payoffs

COOPERATE = 0
DEFECT = 1


class IteratedPrisonersDilemma(MatrixGameEnv):
    """Iterated Prisoner's Dilemma.

    Actions: ``0`` = cooperate (C), ``1`` = defect (D). Payoffs of the row
    player (the game is symmetric)::

                 C    D
            C  ( R ,  S )
            D  ( T ,  P )

    A Prisoner's Dilemma requires ``T > R > P > S``: defection strictly
    dominates, yet mutual cooperation beats mutual defection. For the
    *iterated* game we also require ``2R > T + S``, so that alternating
    exploitation (CD, DC, ...) pays less than steady mutual cooperation.

    The defaults ``(R, S, T, P) = (3, 0, 5, 1)`` are Axelrod's tournament
    payoffs. LOLA (Foerster et al., 2018) uses ``(-1, -3, 0, -2)``, i.e.
    ``IteratedPrisonersDilemma(reward=-1, sucker=-3, temptation=0, punishment=-2)``.

    Args:
        reward: R, mutual cooperation.
        sucker: S, cooperating against a defector.
        temptation: T, defecting against a cooperator.
        punishment: P, mutual defection.
        num_rounds, memory, noise, render_mode: see ``MatrixGameEnv``.
    """

    metadata = {
        "name": "iterated_prisoners_dilemma",
        "render_modes": ["ansi"],
        "is_parallelizable": True,
    }

    def __init__(
        self,
        reward: float = 3.0,
        sucker: float = 0.0,
        temptation: float = 5.0,
        punishment: float = 1.0,
        num_rounds: int = 100,
        memory: int = 1,
        noise: float = 0.0,
        render_mode: str | None = None,
    ) -> None:
        if not temptation > reward > punishment > sucker:
            raise ValueError(
                "A Prisoner's Dilemma requires T > R > P > S, got "
                f"T={temptation}, R={reward}, P={punishment}, S={sucker}."
            )
        if not 2 * reward > temptation + sucker:
            raise ValueError(
                "The iterated Prisoner's Dilemma requires 2R > T + S, got "
                f"2R={2 * reward}, T+S={temptation + sucker}."
            )
        self.reward = float(reward)
        self.sucker = float(sucker)
        self.temptation = float(temptation)
        self.punishment = float(punishment)

        payoffs = symmetric_2x2_payoffs(reward, sucker, temptation, punishment)
        super().__init__(
            payoff_row=payoffs,
            payoff_col=payoffs.T,
            action_names=(("C", "D"), ("C", "D")),
            num_rounds=num_rounds,
            memory=memory,
            noise=noise,
            render_mode=render_mode,
        )
