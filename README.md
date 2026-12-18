# TFM — Learning Opponent-Specific Reciprocity in Multi-Agent RL

Master's thesis repository. Working topic: can a MARL agent learn
opponent-specific cooperation, retaliation and forgiveness from interaction
histories, and does modelling an opponent's strategic reasoning (level-k,
opponent shaping) improve those decisions?

See [`docs/research_note.md`](docs/research_note.md) for the current research
direction (a working draft, not yet verified).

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
