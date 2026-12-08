"""Do some coaches win more close finishes than the game state says they should?

A close finish is a regular-season game within 5 points at the 5:00 mark of the 4th
quarter. The win-probability model (score, clock, possession, team ratings) gives each one
a chance for the home team. On top of it, each coach gets an effect, partially pooled
toward zero, so

    log-odds the home team wins = model log-odds + effect[home coach] - effect[away coach]

The spread of the effects (tau) is chosen by cross-validation on the training seasons only:
tau = 0 means "no coach effect beyond the state". Then, on the frozen held-out season
(benchmark.TEST_FROM), the coach effects must beat the model alone with a 95% range that
excludes zero (Derek's rule for game prediction). An effect here is a coach together with
his rosters' closing: this does not separate the two. The page does not change.

Usage:
    python -m coachmodel.close_game_coaches
"""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from coachmodel.baseline import before_frozen_end
from coachmodel.benchmark import TEST_FROM, verdict
from coachmodel.build_db import DATABASE_PATH
from coachmodel.coach_effects import bootstrap_improvement, row_log_loss
from coachmodel.win_probability import WinProbability, load_rows

CLOSE_MARGIN = 5
SECONDS_LEFT = 300
TAU_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
FOLDS = 5

CLOSE_FINISHES_SQL = f"""
    -- The state at the 5:00 mark: each game's last play with at least 5:00 left in the 4th,
    -- kept when the margin is within {CLOSE_MARGIN}, with both head coaches.
    WITH at_mark AS (
        SELECT * FROM rows
        WHERE season_type = 'Regular Season' AND period = 4 AND seconds_left >= {SECONDS_LEFT}
        QUALIFY row_number() OVER (PARTITION BY game_id ORDER BY seconds_left, action_id DESC) = 1
    )
    SELECT m.*, home.coach_name AS home_coach, away.coach_name AS away_coach
    FROM at_mark AS m
    JOIN games AS g USING (game_id)
    JOIN game_coaches AS home ON home.game_id = m.game_id AND home.team_id = g.home_team_id
    JOIN game_coaches AS away ON away.game_id = m.game_id AND away.team_id = g.away_team_id
    WHERE abs(m.home_margin) <= {CLOSE_MARGIN}
    ORDER BY m.game_date, m.game_id
"""


def fit_effects(offset, home_index, away_index, labels, coaches: int, tau: float) -> np.ndarray:
    """Penalized maximum likelihood: each coach's effect, with a normal(0, tau) penalty."""
    if tau == 0:
        return np.zeros(coaches)

    def loss_and_gradient(effects):
        log_odds = offset + effects[home_index] - effects[away_index]
        residual = expit(log_odds) - labels
        gradient = np.bincount(home_index, residual, coaches) - np.bincount(away_index, residual, coaches)
        return row_log_loss(labels, log_odds).sum() + effects @ effects / (2 * tau ** 2), gradient + effects / tau ** 2

    return minimize(loss_and_gradient, np.zeros(coaches), jac=True, method="L-BFGS-B").x


def with_effects(games: pd.DataFrame, offset, effects: pd.Series) -> np.ndarray:
    """Model log-odds plus the home coach's effect minus the away coach's (0 if unseen)."""
    return (offset + games["home_coach"].map(effects).fillna(0).to_numpy()
            - games["away_coach"].map(effects).fillna(0).to_numpy())


def fit(games: pd.DataFrame, offset, tau: float) -> pd.Series:
    coaches = pd.Index(sorted(set(games["home_coach"]) | set(games["away_coach"])))
    effects = fit_effects(offset, coaches.get_indexer(games["home_coach"]), coaches.get_indexer(games["away_coach"]),
                          games["home_won"].to_numpy(dtype=float), len(coaches), tau)
    return pd.Series(effects, index=coaches)


def cross_validated_tau(games: pd.DataFrame, offset, rng) -> tuple[float, pd.Series]:
    """The tau with the lowest held-out log loss over game folds, and each tau's loss."""
    fold = rng.integers(0, FOLDS, len(games))
    losses = {}
    for tau in TAU_GRID:
        total = 0.0
        for k in range(FOLDS):
            inside, outside = fold != k, fold == k
            effects = fit(games[inside], offset[inside], tau)
            total += row_log_loss(games["home_won"].to_numpy()[outside],
                                  with_effects(games[outside], offset[outside], effects)).sum()
        losses[tau] = total / len(games)
    losses = pd.Series(losses)
    return float(losses.idxmin()), losses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    args = parser.parse_args()
    with duckdb.connect(str(args.database), read_only=True) as connection:
        rows = before_frozen_end(load_rows(connection))
        games = before_frozen_end(connection.sql(CLOSE_FINISHES_SQL).df())
    is_train = rows["game_date"] < pd.Timestamp(TEST_FROM)
    model = WinProbability().fit(rows[is_train])
    games["home_won"] = games["home_won"].astype(int)
    offset = logit(np.clip(model.predict_rows(games), 1e-6, 1 - 1e-6))
    train = (games["game_date"] < pd.Timestamp(TEST_FROM)).to_numpy()
    test = ~train
    print(f"close finishes (within {CLOSE_MARGIN} at 5:00 of the 4th): {train.sum():,} before {TEST_FROM}, {test.sum():,} after")

    tau, losses = cross_validated_tau(games[train].reset_index(drop=True), offset[train], np.random.default_rng(124))
    print("\ncross-validated log loss on the training seasons, by tau:")
    print(losses.round(5).to_string())
    print(f"chosen tau: {tau}")

    effects = fit(games[train], offset[train], tau)
    labels, test_games = games.loc[test, "home_won"].to_numpy(), games[test]
    base = row_log_loss(labels, offset[test])
    coach = row_log_loss(labels, with_effects(test_games, offset[test], effects))
    low, high = np.percentile(bootstrap_improvement(test_games["game_id"].to_numpy(), base, coach,
                                                    np.random.default_rng(124)), [2.5, 97.5])
    print(f"\nheld-out {TEST_FROM[:4]}-{int(TEST_FROM[2:4]) + 1}: model alone log loss {base.mean():.4f}, "
          f"with coach effects {coach.mean():.4f}")
    print(f"gain {1 - coach.sum() / base.sum():+.2%} ({low:+.2%} to {high:+.2%})  {verdict(low, high)}")
    print(f"model alone: home team won {labels.mean():.1%} of these, model said {expit(offset[test]).mean():.1%} on average")
    if tau > 0:
        print("\nlargest coach effects (log-odds; 0.1 is about 2.5 points of win chance in a coin-flip finish):")
        print(effects.sort_values().iloc[[0, 1, 2, -3, -2, -1]].round(3).to_string())


if __name__ == "__main__":
    main()
