# ABS Challenges

Analysis of MLB ABS challenge decisions, player parameters, and win probability.

Starting inputs in `data/`: `batter_confirmed.csv`, `batter_overturned.csv`,
`catcher_confirmed.csv`, `catcher_overturned.csv`, `pitcher_confirmed.csv`, and
`pitcher_overturned.csv`. Cleaning also retrieves 2026 Statcast pitches and player names.

Run from the repository root, in order:

```sh
python scripts/clean_data.py
python scripts/build_transitions.py
python scripts/optimize_thresholds.py
python scripts/learn_player_parameters.py
python scripts/evaluate_players.py
python scripts/plot_players.py
```

Settings are in `scripts/config.py`. Scripts write to `data/`, `distributions/`,
`results/`, and `figures/`, replacing the corresponding saved outputs.
