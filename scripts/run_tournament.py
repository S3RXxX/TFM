"""Run a round-robin tournament of fixed strategies in a two-action matrix game.

Examples:
    python scripts/run_tournament.py
    python scripts/run_tournament.py --game chicken --rounds 200 --repetitions 20 --noise 0.05
    python scripts/run_tournament.py --strategies tft grim wsls all_d --out results/runs/my_run

Learned agents are added in code: append ``Participant.from_policy(name, policy)``
(or a ``Participant`` whose ``make_agent`` returns your ``Agent``) to the list of
participants passed to ``run_round_robin``.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from tfm.envs import make
from tfm.evaluation import run_round_robin, static_participants
from tfm.opponents import STRATEGIES

GAMES = ("ipd", "chicken", "matching_pennies")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--game", choices=GAMES, default="ipd")
    parser.add_argument("--rounds", type=int, default=200, help="rounds per episode")
    parser.add_argument("--repetitions", type=int, default=10, help="episodes per ordered pair")
    parser.add_argument("--noise", type=float, default=0.0, help="execution-error probability")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--strategies", nargs="+", choices=sorted(STRATEGIES), default=list(STRATEGIES)
    )
    parser.add_argument("--no-self-play", action="store_true")
    parser.add_argument("--out", type=Path, default=None, help="output folder for CSV files")
    args = parser.parse_args()

    result = run_round_robin(
        lambda: make(args.game, num_rounds=args.rounds, noise=args.noise),
        static_participants(args.strategies),
        repetitions=args.repetitions,
        self_play=not args.no_self_play,
        seed=args.seed,
    )
    print(
        f"{args.game}: {args.rounds} rounds, {args.repetitions} repetitions, noise {args.noise}\n"
    )
    print(result.format_table())

    out = args.out
    if out is None:
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        out = (
            Path("results/runs/tournament")
            / f"{stamp}_{args.game}_noise{args.noise}_seed{args.seed}"
        )
    result.save_csv(out)
    print(f"\nSaved results to {out}/")


if __name__ == "__main__":
    main()
