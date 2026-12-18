"""Evaluation: running episodes and tournaments, metrics."""

from tfm.evaluation.episode import EpisodeOutcome, run_episode
from tfm.evaluation.tournament import (
    LEARNED,
    STATIC,
    MatchRecord,
    Participant,
    TournamentResult,
    run_round_robin,
    static_participants,
)

__all__ = [
    "LEARNED",
    "STATIC",
    "EpisodeOutcome",
    "MatchRecord",
    "Participant",
    "TournamentResult",
    "run_episode",
    "run_round_robin",
    "static_participants",
]
