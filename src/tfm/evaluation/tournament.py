"""Round-robin tournament between agents (learned and fixed) in two-player games.

Every ordered pair of participants plays ``repetitions`` episodes, so each
pair meets in both seats (``player_0`` and ``player_1``); with
``self_play=True`` every participant also plays against a copy of itself.
Participants carry a *group* label (``"static"`` for fixed strategies,
``"learned"`` for trained agents by default), and the result can be
aggregated per pair of groups: learned vs static, static vs learned, etc.

Example::

    participants = static_participants() + [
        Participant.from_policy("my_agent", my_policy),        # group "learned"
    ]
    result = run_round_robin(lambda: make("ipd", num_rounds=100), participants,
                             repetitions=10, seed=0)
    print(result.format_table())
    result.group_payoffs()[("learned", "static")]
"""

from __future__ import annotations

import csv
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tfm.agents.base import Agent
from tfm.agents.policy_agent import PolicyAgent, PolicyFn
from tfm.agents.strategy_agent import StrategyAgent
from tfm.envs.base import RepeatedGameEnv, _is_int
from tfm.envs.matrix_game import MatrixGameEnv
from tfm.evaluation.episode import run_episode
from tfm.opponents import STRATEGIES, make_strategy

STATIC = "static"
LEARNED = "learned"


@dataclass(frozen=True)
class Participant:
    """A tournament entrant.

    Attributes:
        name: Unique display name.
        make_agent: Creates a fresh ``Agent``; called for every match, so that
            the two seats of a self-play match get independent objects. For a
            learned agent it can wrap the same frozen trained policy each time.
        group: Label used to aggregate results (e.g. ``"static"`` / ``"learned"``).
    """

    name: str
    make_agent: Callable[[], Agent]
    group: str = STATIC

    @classmethod
    def from_strategy(
        cls, strategy: str, name: str | None = None, group: str = STATIC, **kwargs: Any
    ) -> Participant:
        """Participant playing a registered fixed strategy.

        Example: ``Participant.from_strategy("gtft", generosity=0.2)``.
        """
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy {strategy!r}; available: {sorted(STRATEGIES)}.")
        display = name if name is not None else strategy

        def make_agent() -> Agent:
            return StrategyAgent(make_strategy(strategy, **kwargs), name=display)

        return cls(name=display, make_agent=make_agent, group=group)

    @classmethod
    def from_policy(cls, name: str, policy: PolicyFn, group: str = LEARNED) -> Participant:
        """Participant acting with ``policy(observation, info, rng)``, e.g. a trained network."""

        def make_agent() -> Agent:
            return PolicyAgent(policy, name=name)

        return cls(name=name, make_agent=make_agent, group=group)


def static_participants(names: Sequence[str] | None = None) -> list[Participant]:
    """Participants for the given registered strategies (default: all of them)."""
    names = list(STRATEGIES) if names is None else list(names)
    return [Participant.from_strategy(name) for name in names]


@dataclass(frozen=True)
class MatchRecord:
    """One episode of the tournament. Tuples are ordered (player_0, player_1)."""

    player_0: str
    player_1: str
    repetition: int
    seed: int | None
    returns: tuple[float, float]
    mean_rewards: tuple[float, float]
    cooperation_rates: tuple[float, float]


class TournamentResult:
    """Results of a round-robin tournament.

    Matrices are indexed ``[i, j]`` = value of participant ``i`` when facing
    participant ``j``, in the order of ``names``, averaged over repetitions
    and over both seats. Diagonal entries are self-play (NaN if not played).
    """

    def __init__(
        self,
        participants: Sequence[Participant],
        records: Sequence[MatchRecord],
        num_rounds: int,
    ) -> None:
        self.names: list[str] = [p.name for p in participants]
        self.groups: dict[str, str] = {p.name: p.group for p in participants}
        self.records: list[MatchRecord] = list(records)
        self.num_rounds = num_rounds

    # -------------------------------------------------------------- matrices
    def _matrix(self, attribute: str) -> np.ndarray:
        index = {name: i for i, name in enumerate(self.names)}
        n = len(self.names)
        cells: list[list[list[float]]] = [[[] for _ in range(n)] for _ in range(n)]
        for record in self.records:
            a, b = index[record.player_0], index[record.player_1]
            value_0, value_1 = getattr(record, attribute)
            cells[a][b].append(value_0)
            cells[b][a].append(value_1)
        matrix = np.full((n, n), np.nan)
        for i in range(n):
            for j in range(n):
                if cells[i][j]:
                    matrix[i, j] = float(np.mean(cells[i][j]))
        return matrix

    def payoff_matrix(self) -> np.ndarray:
        """Mean reward per round of row participant against column participant."""
        return self._matrix("mean_rewards")

    def cooperation_matrix(self) -> np.ndarray:
        """Fraction of rounds in which the row participant played action 0 (cooperate).

        NaN unless the game is a two-action matrix game.
        """
        return self._matrix("cooperation_rates")

    # ------------------------------------------------------------ summaries
    def scores(self, exclude_self: bool = False) -> dict[str, float]:
        """Mean reward per round of each participant, averaged over its opponents."""
        matrix = self.payoff_matrix()
        if exclude_self:
            np.fill_diagonal(matrix, np.nan)
        return {name: _nanmean(matrix[i]) for i, name in enumerate(self.names)}

    def ranking(self, exclude_self: bool = False) -> list[tuple[str, float]]:
        """Participants sorted by score, best first (ties keep the input order)."""
        scores = self.scores(exclude_self)
        return sorted(scores.items(), key=lambda item: -item[1])

    def group_payoffs(self, exclude_self: bool = False) -> dict[tuple[str, str], float]:
        """Mean reward per round of group A's participants against group B's.

        Keys are ``(group_a, group_b)`` for every pair of groups present, e.g.
        ``("learned", "static")``: how learned agents fare against fixed ones.
        Every pairing (cell of the payoff matrix) has equal weight.
        """
        matrix = self.payoff_matrix()
        if exclude_self:
            np.fill_diagonal(matrix, np.nan)
        groups = sorted(set(self.groups.values()))
        result = {}
        for group_a in groups:
            rows = [i for i, name in enumerate(self.names) if self.groups[name] == group_a]
            for group_b in groups:
                cols = [j for j, name in enumerate(self.names) if self.groups[name] == group_b]
                result[(group_a, group_b)] = _nanmean(matrix[np.ix_(rows, cols)])
        return result

    # ----------------------------------------------------------------- export
    def to_rows(self) -> list[dict[str, Any]]:
        """One flat dict per episode, convenient for CSV files or pandas."""
        rows = []
        for record in self.records:
            rows.append(
                {
                    "player_0": record.player_0,
                    "player_1": record.player_1,
                    "group_0": self.groups[record.player_0],
                    "group_1": self.groups[record.player_1],
                    "repetition": record.repetition,
                    "seed": record.seed,
                    "return_0": record.returns[0],
                    "return_1": record.returns[1],
                    "mean_reward_0": record.mean_rewards[0],
                    "mean_reward_1": record.mean_rewards[1],
                    "cooperation_rate_0": record.cooperation_rates[0],
                    "cooperation_rate_1": record.cooperation_rates[1],
                }
            )
        return rows

    def save_csv(self, directory: str | Path) -> None:
        """Write ``matches.csv`` (one row per episode) and ``payoff_matrix.csv``."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        rows = self.to_rows()
        with open(directory / "matches.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with open(directory / "payoff_matrix.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["row_vs_column", *self.names])
            for name, values in zip(self.names, self.payoff_matrix(), strict=True):
                writer.writerow([name, *values.tolist()])

    def format_table(self, digits: int = 2) -> str:
        """Payoff matrix and ranking as plain text."""
        width = max(8, *(len(name) for name in self.names)) + 1
        lines = ["Mean reward per round (row vs column):"]
        lines.append(" " * width + "".join(name.rjust(width) for name in self.names))
        for name, values in zip(self.names, self.payoff_matrix(), strict=True):
            cells = "".join(
                ("-" if math.isnan(v) else f"{v:.{digits}f}").rjust(width) for v in values
            )
            lines.append(name.ljust(width) + cells)
        lines.append("")
        lines.append("Ranking (mean reward per round):")
        for position, (name, score) in enumerate(self.ranking(), start=1):
            lines.append(
                f"{position:>3}. {name.ljust(width)} {score:.{digits}f}  [{self.groups[name]}]"
            )
        return "\n".join(lines)


def _nanmean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    finite = values[~np.isnan(values)]
    return float(finite.mean()) if finite.size else math.nan


def run_round_robin(
    env_factory: Callable[[], RepeatedGameEnv],
    participants: Sequence[Participant],
    repetitions: int = 1,
    self_play: bool = True,
    seed: int | None = None,
) -> TournamentResult:
    """Play a round-robin tournament.

    Every ordered pair ``(i, j)`` of participants (with ``i != j``, plus
    ``i == j`` if ``self_play``) plays ``repetitions`` episodes with ``i`` as
    ``player_0`` and ``j`` as ``player_1``. Each episode uses fresh agents
    from ``Participant.make_agent``.

    Args:
        env_factory: Creates the (two-player) environment; called once.
        participants: Entrants, with unique names.
        repetitions: Episodes per ordered pair.
        self_play: Whether participants also play against themselves.
        seed: Makes the whole tournament reproducible. Every episode gets its
            own seed derived from ``(seed, i, j, repetition)``.
    """
    if not _is_int(repetitions) or repetitions < 1:
        raise ValueError(f"repetitions must be a positive integer, got {repetitions!r}.")
    names = [p.name for p in participants]
    if len(set(names)) != len(names):
        raise ValueError(f"Participant names must be unique, got {names}.")
    if len(participants) < (1 if self_play else 2):
        raise ValueError("Not enough participants for a tournament.")

    env = env_factory()
    if not isinstance(env, RepeatedGameEnv) or len(env.possible_agents) != 2:
        raise ValueError("The tournament needs a two-player RepeatedGameEnv.")
    seat_0, seat_1 = env.possible_agents
    two_action_matrix_game = isinstance(env, MatrixGameEnv) and all(
        env.num_actions(seat) == 2 for seat in env.possible_agents
    )
    for participant in participants:
        agent = participant.make_agent()
        if not isinstance(agent, Agent):
            raise TypeError(f"{participant.name}: make_agent() must return an Agent.")
        if isinstance(agent, StrategyAgent) and not two_action_matrix_game:
            raise ValueError(
                f"{participant.name} is a fixed strategy; these need a two-action matrix game."
            )

    records = []
    for i, first in enumerate(participants):
        for j, second in enumerate(participants):
            if i == j and not self_play:
                continue
            for repetition in range(repetitions):
                episode_seed = None
                if seed is not None:
                    sequence = np.random.SeedSequence([seed, i, j, repetition])
                    episode_seed = int(sequence.generate_state(1)[0])
                agents = {seat_0: first.make_agent(), seat_1: second.make_agent()}
                outcome = run_episode(env, agents, seed=episode_seed)
                returns = (outcome.returns[seat_0], outcome.returns[seat_1])
                if two_action_matrix_game:
                    actions = np.array([[r[seat_0], r[seat_1]] for r in outcome.round_actions])
                    cooperation = tuple(float(rate) for rate in (actions == 0).mean(axis=0))
                else:
                    cooperation = (math.nan, math.nan)
                records.append(
                    MatchRecord(
                        player_0=first.name,
                        player_1=second.name,
                        repetition=repetition,
                        seed=episode_seed,
                        returns=returns,
                        mean_rewards=(returns[0] / env.num_rounds, returns[1] / env.num_rounds),
                        cooperation_rates=cooperation,
                    )
                )
    env.close()
    return TournamentResult(participants, records, env.num_rounds)
