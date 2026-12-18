"""Classic fixed strategies for repeated two-action games (e.g. the IPD)."""

from __future__ import annotations

from tfm.opponents.base import COOPERATE, DEFECT, MemoryOneStrategy, Strategy


class AlwaysCooperate(MemoryOneStrategy):
    """AllC: always cooperate."""

    name = "all_c"

    def __init__(self) -> None:
        super().__init__(initial=1.0, probabilities=(1.0, 1.0, 1.0, 1.0))


class AlwaysDefect(MemoryOneStrategy):
    """AllD: always defect."""

    name = "all_d"

    def __init__(self) -> None:
        super().__init__(initial=0.0, probabilities=(0.0, 0.0, 0.0, 0.0))


class RandomStrategy(MemoryOneStrategy):
    """Cooperate with probability ``p_cooperate`` in every round, independently."""

    name = "random"

    def __init__(self, p_cooperate: float = 0.5) -> None:
        super().__init__(initial=p_cooperate, probabilities=(p_cooperate,) * 4)
        self.p_cooperate = self.initial


class TitForTat(MemoryOneStrategy):
    """TFT: cooperate first, then copy the opponent's previous action (Axelrod, 1984)."""

    name = "tft"

    def __init__(self) -> None:
        super().__init__(initial=1.0, probabilities=(1.0, 0.0, 1.0, 0.0))


class SuspiciousTitForTat(MemoryOneStrategy):
    """STFT: defect first, then copy the opponent's previous action."""

    name = "stft"

    def __init__(self) -> None:
        super().__init__(initial=0.0, probabilities=(1.0, 0.0, 1.0, 0.0))


class GenerousTitForTat(MemoryOneStrategy):
    """GTFT: like TFT, but after an opponent's defection cooperate with probability ``generosity``.

    Nowak & Sigmund (1992) give the most generous value that still cannot be
    invaded by defectors as ``min(1 - (T - R) / (R - S), (R - P) / (T - P))``,
    available as ``GenerousTitForTat.optimal_generosity``. For the default IPD
    payoffs (R, S, T, P) = (3, 0, 5, 1) this is 1/3, the default here.
    """

    name = "gtft"

    def __init__(self, generosity: float = 1.0 / 3.0) -> None:
        super().__init__(initial=1.0, probabilities=(1.0, generosity, 1.0, generosity))
        self.generosity = float(generosity)

    @staticmethod
    def optimal_generosity(
        reward: float, sucker: float, temptation: float, punishment: float
    ) -> float:
        """``min(1 - (T - R) / (R - S), (R - P) / (T - P))`` for a Prisoner's Dilemma."""
        if not temptation > reward > punishment > sucker:
            raise ValueError("Requires a Prisoner's Dilemma: T > R > P > S.")
        return min(
            1 - (temptation - reward) / (reward - sucker),
            (reward - punishment) / (temptation - punishment),
        )


class WinStayLoseShift(MemoryOneStrategy):
    """WSLS (Pavlov): repeat the previous action after a good outcome, switch after a bad one.

    In the Prisoner's Dilemma the good outcomes are R (CC) and T (DC) and the
    bad ones S (CD) and P (DD), so WSLS cooperates exactly when both players
    played the same action in the previous round (Nowak & Sigmund, 1993).
    It cooperates in the first round.
    """

    name = "wsls"

    def __init__(self) -> None:
        super().__init__(initial=1.0, probabilities=(1.0, 0.0, 0.0, 1.0))


class GrimTrigger(Strategy):
    """Grim Trigger: cooperate until the opponent defects once, then defect forever."""

    name = "grim"

    def __init__(self) -> None:
        super().__init__()
        self.triggered = False

    def _on_reset(self) -> None:
        self.triggered = False

    def _on_observe(self, own_action: int, opponent_action: int) -> None:
        if opponent_action == DEFECT:
            self.triggered = True

    def _act(self) -> int:
        return DEFECT if self.triggered else COOPERATE


class TitForTwoTats(Strategy):
    """TF2T: defect only if the opponent defected in each of the last two rounds."""

    name = "tf2t"

    def _act(self) -> int:
        last_two = [opponent for _, opponent in self.history[-2:]]
        return DEFECT if last_two == [DEFECT, DEFECT] else COOPERATE
