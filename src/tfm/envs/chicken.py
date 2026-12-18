"""Iterated game of Chicken (Hawk-Dove)."""

from __future__ import annotations

from tfm.envs.matrix_game import MatrixGameEnv, symmetric_2x2_payoffs

SWERVE = 0
STRAIGHT = 1


class IteratedChicken(MatrixGameEnv):
    """Iterated game of Chicken.

    Two drivers head towards each other. Actions: ``0`` = swerve (the
    cooperative action, "dove"), ``1`` = go straight (the aggressive action,
    "hawk"). Payoffs of the row player (the game is symmetric), named as in
    the Prisoner's Dilemma::

                     Swerve   Straight
          Swerve    (  R   ,    S    )
          Straight  (  T   ,    P    )

    Chicken requires ``T > R > S > P``: unlike the Prisoner's Dilemma, being
    exploited (S) is better than mutual aggression (P, the crash). The stage
    game therefore has two pure Nash equilibria, (Straight, Swerve) and
    (Swerve, Straight), plus one mixed equilibrium.

    The defaults ``(R, S, T, P) = (0, -1, 1, -10)`` are a common textbook
    choice.

    Args:
        reward: R, both swerve.
        sucker: S, swerving while the opponent goes straight.
        temptation: T, going straight while the opponent swerves.
        punishment: P, both go straight (crash).
        num_rounds, memory, noise, render_mode: see ``MatrixGameEnv``.
    """

    metadata = {
        "name": "iterated_chicken",
        "render_modes": ["ansi"],
        "is_parallelizable": True,
    }

    def __init__(
        self,
        reward: float = 0.0,
        sucker: float = -1.0,
        temptation: float = 1.0,
        punishment: float = -10.0,
        num_rounds: int = 100,
        memory: int = 1,
        noise: float = 0.0,
        render_mode: str | None = None,
    ) -> None:
        if not temptation > reward > sucker > punishment:
            raise ValueError(
                "Chicken requires T > R > S > P, got "
                f"T={temptation}, R={reward}, S={sucker}, P={punishment}."
            )
        self.reward = float(reward)
        self.sucker = float(sucker)
        self.temptation = float(temptation)
        self.punishment = float(punishment)

        payoffs = symmetric_2x2_payoffs(reward, sucker, temptation, punishment)
        super().__init__(
            payoff_row=payoffs,
            payoff_col=payoffs.T,
            action_names=(("Swerve", "Straight"), ("Swerve", "Straight")),
            num_rounds=num_rounds,
            memory=memory,
            noise=noise,
            render_mode=render_mode,
        )
