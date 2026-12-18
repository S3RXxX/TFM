"""Multi-agent game environments (PettingZoo Parallel API)."""

from tfm.envs.base import MultiAgentEnv, RepeatedGameEnv, RoundRecord
from tfm.envs.chicken import STRAIGHT, SWERVE, IteratedChicken
from tfm.envs.matching_pennies import HEADS, TAILS, IteratedMatchingPennies
from tfm.envs.matrix_game import PLAYER_0, PLAYER_1, MatrixGameEnv, symmetric_2x2_payoffs
from tfm.envs.prisoners_dilemma import COOPERATE, DEFECT, IteratedPrisonersDilemma
from tfm.envs.registry import ENVIRONMENTS, make
from tfm.envs.tandem import TandemGameEnv, tandem_gradients, tandem_losses
from tfm.envs.ultimatum import (
    ACCEPT,
    REJECT,
    WAIT,
    SequentialUltimatumGameEnv,
    UltimatumGameEnv,
)

__all__ = [
    "ACCEPT",
    "REJECT",
    "WAIT",
    "SequentialUltimatumGameEnv",
    "COOPERATE",
    "DEFECT",
    "ENVIRONMENTS",
    "HEADS",
    "PLAYER_0",
    "PLAYER_1",
    "STRAIGHT",
    "SWERVE",
    "TAILS",
    "IteratedChicken",
    "IteratedMatchingPennies",
    "IteratedPrisonersDilemma",
    "MatrixGameEnv",
    "MultiAgentEnv",
    "RepeatedGameEnv",
    "RoundRecord",
    "TandemGameEnv",
    "UltimatumGameEnv",
    "make",
    "symmetric_2x2_payoffs",
    "tandem_gradients",
    "tandem_losses",
]
