# TFM — Learning Opponent-Specific Reciprocity in Multi-Agent RL

Master's thesis repository. Working topic: can a MARL agent learn
opponent-specific cooperation, retaliation and forgiveness from interaction
histories, and does modelling an opponent's strategic reasoning (level-k,
opponent shaping) improve those decisions?

See [`docs/research_note.md`](docs/research_note.md) for the current research
direction (a working draft, not yet verified).

## Setup

Requires Python >= 3.10.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                      # run the tests
ruff check src tests        # lint
```

## Environments

All games follow the [PettingZoo](https://pettingzoo.farama.org/) Parallel API
(the multi-agent version of the Gymnasium API) and live in `src/tfm/envs/`:

| Name (`make(...)`) | Class | Game |
|---|---|---|
| `"ipd"` | `IteratedPrisonersDilemma` | Iterated Prisoner's Dilemma (default payoffs R,S,T,P = 3,0,5,1) |
| `"matching_pennies"` | `IteratedMatchingPennies` | Zero-sum; `player_0` matches, `player_1` mismatches |
| `"chicken"` | `IteratedChicken` | Chicken / Hawk-Dove (default R,S,T,P = 0,-1,1,-10) |
| `"ultimatum"` | `UltimatumGameEnv` | Repeated ultimatum game, strategy method: offer and acceptance threshold chosen simultaneously |
| `"ultimatum_sequential"` | `SequentialUltimatumGameEnv` | Repeated ultimatum game in two steps: offer, then accept/reject after seeing it (uses action masks) |
| `"tandem"` | `TandemGameEnv` | Tandem game of Letcher et al. (2019), continuous actions |

```python
from tfm.envs import make

env = make("ipd", num_rounds=100, memory=1, noise=0.05)
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {agent: env.action_space(agent).sample() for agent in env.agents}
    obs, rewards, terminations, truncations, infos = env.step(actions)
```

Observations contain the last `memory` rounds, each seen from the observing
agent's perspective; `env.history` keeps the full interaction history of the
episode. Games where only one player moves at a time report the allowed
actions in `infos[agent]["action_mask"]`; sample with
`env.action_space(agent).sample(mask=infos[agent]["action_mask"])`.
Class hierarchy: `MultiAgentEnv` (API) -> `RepeatedGameEnv`
(rounds, history, observations) -> `MatrixGameEnv` / ultimatum games /
`TandemGameEnv` -> concrete games.

## Fixed-strategy opponents

`src/tfm/opponents/` contains classic strategies for two-action games
(action 0 = cooperate, 1 = defect): `all_c`, `all_d`, `random`, `tft`,
`stft` (suspicious TFT), `gtft` (generous TFT), `tf2t`, `grim` and `wsls`.
All except Grim Trigger and TF2T are `MemoryOneStrategy` instances, defined
by their cooperation probabilities after CC, CD, DC and DD.

```python
from tfm.envs import make
from tfm.opponents import make_strategy, play_episode

result = play_episode(
    make("ipd", num_rounds=100, noise=0.05),
    {"player_0": make_strategy("tft"), "player_1": make_strategy("grim")},
    seed=0,
)
result.returns, result.cooperation_rates
```

To use a strategy as the opponent of a learning agent: call `reset(seed)`
at the start of the episode, `act()` for its action each round, and
`observe(own_action, opponent_action)` with the executed actions from
`infos[agent]["actions"]` after each step.

## Agents and tournaments

Every player implements the `Agent` interface (`src/tfm/agents/`):
`reset(seed, agent_id)`, `act(observation, info)` and `observe(...)` after each
step. Learned agents implement it directly; `StrategyAgent` wraps a fixed
strategy and `PolicyAgent` wraps any trained policy function
`policy(observation, info, rng) -> action`.

`run_round_robin` (`src/tfm/evaluation/`) plays every ordered pair of
participants (both seats, plus self-play), learned and fixed alike:

```python
from tfm.envs import make
from tfm.evaluation import Participant, run_round_robin, static_participants

participants = static_participants() + [Participant.from_policy("my_agent", my_policy)]
result = run_round_robin(lambda: make("ipd", num_rounds=200), participants,
                         repetitions=10, seed=0)
print(result.format_table())            # payoff matrix and ranking
result.group_payoffs()                  # {("learned", "static"): ..., ("static", "learned"): ..., ...}
result.save_csv("results/runs/tournament/my_run")
```

From the command line (fixed strategies only):
`python scripts/run_tournament.py --game ipd --rounds 200 --repetitions 10 --noise 0.05`.

## Repository layout

| Folder | Contents |
|---|---|
| `src/tfm/` | Python package with all reusable code |
| `src/tfm/envs/` | Environments: iterated matrix games (IPD, ...), later sequential social dilemmas |
| `src/tfm/agents/` | Learning agents: independent RL, history-conditioned, LOLA/POLA, level-k, ... |
| `src/tfm/opponents/` | Fixed strategies used as opponents/baselines (AllC, AllD, TFT, GTFT, Grim, WSLS, ...) |
| `src/tfm/training/` | Training loops and population/tournament runners |
| `src/tfm/evaluation/` | Metrics: returns, cooperation rate, retaliation, forgiveness, exploitability, welfare |
| `src/tfm/utils/` | Logging, seeding, I/O helpers |
| `configs/` | Experiment configuration files (one per experiment) |
| `scripts/` | Entry points: run experiments, aggregate results, make plots |
| `notebooks/` | Exploratory analysis and quick prototypes |
| `tests/` | Unit tests (e.g. check fixed strategies and payoffs are correct) |
| `results/` | Experiment outputs (see `results/README.md`) |
| `plots/` | Generated figures |
| `report/` | Thesis manuscript (LaTeX) |
| `literature/` | Reading notes and bibliography |
| `docs/` | Research notes, proposal, supervisor meeting notes |
| `slides/` | Presentations (progress meetings, defence) |

## Roadmap

1. Iterated Prisoner's Dilemma with fixed-strategy opponents and baselines.
2. Learned, history-conditioned reciprocity; opponent shaping; level-k reasoning.
3. Sequential social dilemmas (e.g. Melting Pot) — only once stage 2 works.
