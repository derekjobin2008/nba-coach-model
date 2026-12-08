# NBA Coach Decision Model

Models opposing NBA coaches' in-game decisions (timeouts, substitutions) from public
play-by-play, to forecast what a bench will do in a given game state and to compare
coaches' revealed policies with a win-probability-optimal policy.

## Layout

| Folder | What goes there |
|---|---|
| `data/raw/` | Raw API pulls (git-ignored, rebuildable) |
| `sql/` | SQL transformations, run in order against DuckDB |
| `src/coachmodel/` | Python: ingestion, model fitting, OR solvers |
| `notebooks/` | Exploration and hand-validation of games |
| `tests/` | pytest tests |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Download data and build the database

```bash
# Download one season of play-by-play (~1,230 games, ~20-30 min; reruns skip cached games)
PYTHONPATH=src .venv/bin/python -m coachmodel.ingest --season 2024-25
# Specific playoff games
PYTHONPATH=src .venv/bin/python -m coachmodel.ingest --season 2023-24 --season-type Playoffs --game-id 0042300237
# A season in progress: fetch the game, player and coach lists again (they change daily),
# then download only finished games not saved yet
PYTHONPATH=src .venv/bin/python -m coachmodel.ingest --season 2026-27 --refresh
# Add a row to data/head_coaches.csv when a team's roster names a new head coach
# (prints NEEDS A PERSON when an interim coach's predecessor has to be added by hand)
PYTHONPATH=src .venv/bin/python -m coachmodel.coach_table_update --season 2026-27
# Run sql/*.sql in order into data/coach.duckdb
PYTHONPATH=src .venv/bin/python -m coachmodel.build_db
```

Tables, built in this order:

| Table | One row per |
|---|---|
| `games` | game (home/away teams, final score) |
| `pbp` | play-by-play action (clock parsed, score carried forward) |
| `player_names` | way a name is written in a game, mapped to a player id |
| `decision_events` | coach timeout or substitution (view `lineup_changes` groups subs per stoppage) |
| `stints` | stretch a player spends on the court |
| `personal_fouls` | personal foul, with the player's and team's running counts |
| `possession` | play: which team has the ball after it (inferred) |
| `team_state` | play per team: margin, possession, fouls, penalty, opponent run, timeouts left, rest |
| `decision_state` | decision, with the game state known at that moment |
| `stoppages` | dead-ball stoppage per team, labeled `called_timeout` (Phase 2 timeout task) |
| `stoppage_players` | on-court player per stoppage, labeled `subbed_out` (Phase 2 substitution task) |
| `team_rating_inputs` | team per game: point differential in earlier games and last season's average |
| `game_coaches` | team per game, with its head coach |

Head coaches come from `data/head_coaches.csv`: each team's opening coach per season plus
every in-season change (firing, interim, leave). Add a row there when a coach changes.
Where it came from and how it is checked: `data/README.md`
(`python -m coachmodel.coach_table_check`).
The roster endpoint is not used as the source (it reports a post-season snapshot that
includes off-season hires) but is checked against the table in `tests/test_full_data.py`.

The NBA stats site stops answering after a few hundred quick requests, so the downloader
paces itself and waits out blocks (up to 15 minutes) instead of skipping games.

## Models

```bash
# Pooled baselines: train on games before the date, evaluate on the rest
PYTHONPATH=src .venv/bin/python -m coachmodel.baseline --task timeout --test-from 2025-03-01
PYTHONPATH=src .venv/bin/python -m coachmodel.baseline --task substitution --test-from 2025-03-01
# Win probability (home team), with optional charts saved to reports/
PYTHONPATH=src .venv/bin/python -m coachmodel.win_probability --chart 0042300237
# Season-by-season check, with and without team ratings
PYTHONPATH=src .venv/bin/python -m coachmodel.win_probability --by-season
# Does foul trouble change how a player plays? (each player vs his own low-foul baseline)
PYTHONPATH=src .venv/bin/python -m coachmodel.foul_trouble_effects
# Phase 3: foul-trouble MDP (backward induction), optimal vs coaches' observed policy
PYTHONPATH=src .venv/bin/python -m coachmodel.foul_trouble
# Player values: regularized adjusted plus-minus from lineup segments
PYTHONPATH=src .venv/bin/python -m coachmodel.player_value
# Are the coach-effect ranges honest? Rolling-origin check (timeouts ~1 minute, substitutions ~1 hour)
PYTHONPATH=src .venv/bin/python -m coachmodel.range_check --task timeout
# What is a timeout worth? (a) during an opponent's run, (b) saved for the last 2 minutes
PYTHONPATH=src .venv/bin/python -m coachmodel.timeout_value
# Does the next-stoppage forecast beat the coach's own average and the league model on 2025-26?
PYTHONPATH=src .venv/bin/python -m coachmodel.forecast_check --task timeout
# How strong are coach habits? Size, split-half reliability, calibration on 2025-26
PYTHONPATH=src .venv/bin/python -m coachmodel.coach_signal --task timeout
# The model benchmark: score every rung (league rate -> coach model -> season-weighted) on the
# frozen 2025-26 test and append the results to reports/benchmark.csv (subs take about an hour)
PYTHONPATH=src .venv/bin/python -m coachmodel.benchmark --task timeout
# Does weighting this season more help? Month-by-month replay of 2025-26 (subs take about an hour)
PYTHONPATH=src .venv/bin/python -m coachmodel.season_replay --task timeout
# Per-coach timeout audit: cost of arriving at the end of close games short of timeouts
PYTHONPATH=src .venv/bin/python -m coachmodel.timeout_audit
# Per-coach audit: what each coach's foul-trouble handling costs (about 3 minutes)
PYTHONPATH=src .venv/bin/python -m coachmodel.foul_trouble_audit
# Do starters benched for early foul trouble get their minutes back?
PYTHONPATH=src .venv/bin/python -m coachmodel.foul_trouble_minutes
# First claim: pooled model + partially pooled head-coach effects, scored on held-out games
PYTHONPATH=src .venv/bin/python -m coachmodel.coach_effects --task timeout --test-from 2025-03-01
# Are starters worth more late in close games? Does RAPM understate starters over bench?
PYTHONPATH=src .venv/bin/python -m coachmodel.close_late_value
PYTHONPATH=src .venv/bin/python -m coachmodel.starter_gap_check
# Full Bayesian check of the ranges (timeouts ~17 minutes; substitutions on 30% of games ~75 minutes)
PYTHONPATH=src .venv/bin/python -m coachmodel.bayes_check --task timeout
# The same ranges averaged over the prior spreads, on all games (timeouts ~2 minutes, subs ~50)
PYTHONPATH=src .venv/bin/python -m coachmodel.spread_averaging --task timeout
# Game prediction, first step: call each 2025-26 game from earlier games only, against
# 'home team wins' and 'better record wins' (seconds; appends to reports/benchmark.csv)
PYTHONPATH=src .venv/bin/python -m coachmodel.game_prediction
# Does knowing who is missing help? Ratings + players who sat out the team's last game, then
# + players who actually sat out (a perfect injury report), on 2025-26 (seconds)
PYTHONPATH=src .venv/bin/python -m coachmodel.missing_players
# Do coaches' habits really change from season to season, beyond chance? (about an hour)
PYTHONPATH=src .venv/bin/python -m coachmodel.season_check
# Do timeout-heavy coaches also substitute more? Each habit fit on a different half of the games
PYTHONPATH=src .venv/bin/python -m coachmodel.style_check
# Plant realistic bugs one at a time and check the tests catch each (about 20 minutes)
PYTHONPATH=src .venv/bin/python scripts/mutation_check.py
```

Feature queries live in `sql/models/` (read by the model code, not part of the build).

## Scout report page

```bash
# Fit the models on every game and build docs/index.html (about 25 minutes)
PYTHONPATH=src .venv/bin/python -m coachmodel.scout_report
# Restyle only: rebuild the page from the cached results in data/scout_data.json
PYTHONPATH=src .venv/bin/python -m coachmodel.scout_report --render
```

During a season, `scripts/daily_update.sh` does the morning update in one go: download
last night's games, update the coach table, rebuild the database and the page, run the
tests (stopping if any fail), then commit and push to the course repository. With
`--publish` it also runs the public copy below.

The page is one self-contained file (the data is embedded) served by GitHub Pages from
`docs/` in the public repository: https://derekjobin2008.github.io/nba-coach-model/

## Public copy

`scripts/publish_public.sh "message"` pushes a clean snapshot of `main` (without the course
files `.claude/`, `.claude-sessions/`, `.githooks/`, `CLAUDE.md`) to the git remote named
`public`. Each run adds one commit to the public repository's own history.

## Test

```bash
.venv/bin/pytest
```

Tests build the pipeline from three saved games in `tests/fixtures/`, so they need no download.
Page tests run the page's JavaScript with Node.js; `tests/test_page_in_browser.py` also opens the
page in a headless Google Chrome at phone and laptop sizes (set `CHROME=/path/to/chrome` if it is
not in the usual place). Both skip when Node.js or Chrome is missing.
`tests/test_page_matches_model.py` refits the timeout model on the full database (about 15
seconds) and fails if the published page's numbers are stale; rebuild the page to fix it.
`tests/test_benchmark.py` fails if the latest recorded coach model no longer beats the league
model, or if a recorded run used different test games.
`tests/test_full_data.py` also checks the full database against public facts (e.g. a fired
coach's record) and skips until the data is downloaded and built.

## License

The code is under the MIT License (see `LICENSE`). It covers the code only. The NBA's
play-by-play and game data, the numbers built from it, the coach names in
`data/head_coaches.csv`, and the team colors are not covered by it and keep their own terms.
