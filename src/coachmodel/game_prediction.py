"""Game prediction, first step: who wins, from what was known before tip-off.

Each 2025-26 regular-season game is predicted from earlier games only, and scored against
two simple rules on the frozen benchmark split (TEST_FROM). Everything is fit on the
seasons before it.
  home team wins      one chance for every game: how often the home team won in training
  better record wins  the home team's chance when its record is better, worse, or level
                      (level includes opening night), each from training
  team ratings        logistic(home edge + slope x rating gap), where a team's rating is its
                      point margin per game so far, blended with last season's
                      (win_probability.team_rating, its blend fit on training margins)
Scored by log loss (how good the stated chances are) with a 95% range from resampling
games, and by accuracy (how often the favorite won). Derek's done line: team ratings beat
"better record wins" with a range that excludes zero. The page does not change.

Usage:
    python -m coachmodel.game_prediction
"""

import argparse
import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from coachmodel.benchmark import RESULTS_PATH, TEST_FROM, commit_id, verdict
from coachmodel.build_db import DATABASE_PATH, REPO_ROOT
from coachmodel.coach_effects import bootstrap_improvement, row_log_loss
from coachmodel.win_probability import fit_rating_weights, rating_gap

FEATURES_SQL = REPO_ROOT / "sql" / "models" / "pregame_features.sql"
LADDER = ["home team wins", "better record wins", "team ratings"]


def record_edge(games: pd.DataFrame) -> np.ndarray:
    """+1 when the home team's record so far is better, -1 when worse, 0 when level
    (including when either team has not played yet)."""
    home = games["home_wins_before"] / games["home_games_before"].where(games["home_games_before"] > 0)
    away = games["away_wins_before"] / games["away_games_before"].where(games["away_games_before"] > 0)
    return np.sign((home - away).fillna(0.0).to_numpy())


def predictions(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each rule's chance that the home team wins every test game, as log-odds."""
    home_rate = train["home_won"].mean()
    edge_train, edge_test = record_edge(train), record_edge(test)
    rate_by_edge = pd.Series(train["home_won"].to_numpy()).groupby(edge_train).mean()
    k_games, prior_weight = fit_rating_weights(train)
    ratings = LogisticRegression(C=1e6).fit(rating_gap(train, k_games, prior_weight).reshape(-1, 1), train["home_won"])
    return {
        "home team wins": np.full(len(test), logit(home_rate)),
        "better record wins": logit(pd.Series(edge_test).map(rate_by_edge).fillna(home_rate).to_numpy()),
        "team ratings": ratings.decision_function(rating_gap(test, k_games, prior_weight).reshape(-1, 1)),
    }


def score(test: pd.DataFrame, log_odds: dict[str, np.ndarray], rng) -> pd.DataFrame:
    """Log loss and accuracy per rule, and each rule's log-loss gain over the one before."""
    labels, games = test["home_won"].to_numpy(), test["game_id"].to_numpy()
    losses = {name: row_log_loss(labels, log_odds[name]) for name in LADDER}
    rows = []
    for below, name in zip([None] + LADDER[:-1], LADDER):
        row = {"model": name, "log_loss": losses[name].mean(),
               "accuracy": np.mean((log_odds[name] > 0) == (labels == 1))}
        if below:
            low, high = np.percentile(bootstrap_improvement(games, losses[below], losses[name], rng), [2.5, 97.5])
            row.update(compared_with=below, gain=1 - losses[name].sum() / losses[below].sum(),
                       low=low, high=high, verdict=verdict(low, high))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    args = parser.parse_args()
    with duckdb.connect(str(args.database), read_only=True) as connection:
        games = connection.sql(FEATURES_SQL.read_text()).df()
    before = pd.to_datetime(games["game_date"]) < pd.Timestamp(TEST_FROM)
    train, test = games[before].reset_index(drop=True), games[~before].reset_index(drop=True)
    table = score(test, predictions(train, test), np.random.default_rng(124))

    print(f"fit on {len(train):,} games before {TEST_FROM}, scored on {len(test):,} games\n")
    for row in table.itertuples():
        line = f"  {row.model:18s} log loss {row.log_loss:.4f}  accuracy {row.accuracy:.1%}"
        if isinstance(row.compared_with, str):
            line += f"   vs {row.compared_with:18s} {row.gain:+.2%} ({row.low:+.2%} to {row.high:+.2%})  {row.verdict}"
        print(line)

    log = table.drop(columns="accuracy")
    log.insert(0, "task", "game winner")
    log.insert(0, "commit", commit_id())
    log.insert(0, "date", datetime.date.today().isoformat())
    log["test_from"], log["test_games"], log["test_rows"] = TEST_FROM, len(test), len(test)
    log.to_csv(RESULTS_PATH, mode="a", header=False, index=False, float_format="%.6g")
    print(f"\nappended to {RESULTS_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
