# Results

- `runs/` — raw outputs of each experiment run (logs, metrics). **Not tracked by git.**
- `checkpoints/` — trained model weights. **Not tracked by git.**
- `tables/` — small, aggregated results (CSV/LaTeX tables) that are tracked and
  used in the report.

Name runs as `<experiment>/<YYYY-MM-DD>_<short-description>_seed<N>/` and save
the config used alongside the outputs so every result can be reproduced.
