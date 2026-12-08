"""Is knowing who is missing worth it? Game prediction with absent players, on 2025-26.

Before building anything that reads injury reports, this measures how much they could
help. A team's rotation going into a game is everyone who played in its previous
RECENT_GAMES games (sql/models/missing_players.sql). Two ways to say who is missing:
  out last game   rotation players who did not play in the team's previous game, assumed
                  still out: knowable before tip-off from the games already in the database
  actually out    rotation players who did not get on the court in this game: what a
                  perfect injury report would say (an upper bound, since it also catches
                  the rare late scratch and a coach's choice to sit someone)

Each missing player costs his team
    his value (points per 48 vs an average player, player_value's RAPM)
    x his usual minutes / 48
plus a replacement term (his usual minutes / 48 alone), because the man who takes his
minutes is usually a bench player, below average. Player values for each season come from
the other seasons before the test season only (never the season being predicted), so a
player's value never contains the games it is used on.

The ladder starts from game_prediction's team ratings and adds the home-minus-away gap in
each missing-player term, first by "out last game", then by "actually out" (logistic
regression, fit on the seasons before 2025-26, scored on the frozen 2025-26 split, each
rung against the one before with a 95% range from resampling games). Results are printed
and appended to reports/benchmark.csv; the page does not change.

Usage:
    python -m coachmodel.missing_players
"""

import argparse
import datetime
from pathlib import Path
from typing import Callable

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from coachmodel.baseline import before_frozen_end
from coachmodel.benchmark import RESULTS_PATH, TEST_FROM, commit_id, verdict
from coachmodel.build_db import DATABASE_PATH, REPO_ROOT
from coachmodel.coach_effects import bootstrap_improvement, row_log_loss
from coachmodel.game_prediction import FEATURES_SQL, calibration
from coachmodel.player_value import FOLDS, SEGMENTS_SQL, fit_player_values
from coachmodel.win_probability import fit_rating_weights, rating_gap

MISSING_SQL = REPO_ROOT / "sql" / "models" / "missing_players.sql"
MISSING_NOW_SQL = REPO_ROOT / "sql" / "models" / "missing_now.sql"
RECENT_GAMES = 10
SIDES = ("home", "away")
TERMS = ("missing_value", "missing_minutes")
# Each rung and the prefix of its missing-player columns (None: ratings alone).
LADDER = {
    "team ratings": None,
    "+ out last game": "last_",       # knowable before tip-off with no injury report
    "+ actually out": "",             # what a perfect injury report would add
}

SEGMENT_SEASONS_SQL = "SELECT game_id, season FROM games"
TEAMS_SQL = "SELECT game_id, home_team_id, away_team_id FROM games WHERE season_type = 'Regular Season'"


def values_without(segments: pd.DataFrame, held_out: set[str]) -> pd.Series:
    """Player values fit on every segment outside the held-out seasons (none, so everyone
    counts as average, when there are too few games to choose the ridge strength)."""
    kept = segments[~segments["season"].isin(held_out)].reset_index(drop=True)
    if kept["game_id"].nunique() < FOLDS:
        return pd.Series(dtype=float)
    values, _, _ = fit_player_values(kept)
    return values


def missing_terms(rotation: pd.DataFrame, values: pd.Series, played: str = "played") -> pd.DataFrame:
    """Per team game: the summed value-minutes and minutes (both per 48) of rotation players
    who did not play by the `played` column. A player with no value (a rookie) counts as
    average, 0."""
    absent = rotation[~rotation[played]].assign(value=lambda frame: frame["person_id"].map(values).fillna(0.0))
    share = absent["usual_minutes"] / 48
    return (absent.assign(missing_value=absent["value"] * share, missing_minutes=share)
            .groupby(["game_id", "team_id"])[list(TERMS)].sum())


def add_missing(games: pd.DataFrame, terms: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """The home-minus-away gap in each missing-player term (0 when nobody was missing), as
    columns named prefix + term + "_gap"."""
    gaps = games[["game_id", "home_team_id", "away_team_id"]].copy()
    for side in SIDES:
        side_terms = terms.rename(columns=lambda name: f"{side}_{name}")
        gaps = gaps.merge(side_terms, left_on=["game_id", f"{side}_team_id"], right_index=True, how="left")
    games = games.copy()
    for term in TERMS:
        games[f"{prefix}{term}_gap"] = (gaps[f"home_{term}"].fillna(0.0) - gaps[f"away_{term}"].fillna(0.0)).to_numpy()
    return games


def ladder(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Log-odds that the home team wins each test game for each rung of LADDER, and each
    missing-player rung's fitted coefficients."""
    k_games, prior_weight = fit_rating_weights(train)
    def columns(frame, prefix):
        gap = rating_gap(frame, k_games, prior_weight).reshape(-1, 1)
        if prefix is None:
            return gap
        return np.hstack([gap, frame[[f"{prefix}{term}_gap" for term in TERMS]].to_numpy()])
    result, coefficients = {}, {}
    for name, prefix in LADDER.items():
        model = LogisticRegression(C=1e6).fit(columns(train, prefix), train["home_won"])
        result[name] = model.decision_function(columns(test, prefix))
        if prefix is not None:
            coefficients[name] = dict(zip(["rating_gap", *TERMS], model.coef_[0]))
    result["coefficients"] = coefficients
    return result


def with_missing(games: pd.DataFrame, segments: pd.DataFrame, rotation: pd.DataFrame,
                 left_out: Callable[[str], set]) -> pd.DataFrame:
    """Both missing-player gaps for every game ("out last game" columns prefixed last_), each
    season's player values fit without the seasons left_out(season) names."""
    terms = []
    for season in sorted(set(games["season"])):
        values = values_without(segments, left_out(season))
        season_rotation = rotation[rotation["game_id"].isin(set(games.loc[games["season"] == season, "game_id"]))]
        terms.append((missing_terms(season_rotation, values), missing_terms(season_rotation, values, "played_previous_game")))
    games = add_missing(games, pd.concat([actual for actual, _ in terms]))
    return add_missing(games, pd.concat([last for _, last in terms]), prefix="last_")


def load(connection: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pregame rows with both team ids, lineup segments with their season, and rotations."""
    games = connection.sql(FEATURES_SQL.read_text()).df().merge(connection.sql(TEAMS_SQL).df(), on="game_id")
    segments = connection.sql(SEGMENTS_SQL.read_text()).df().merge(connection.sql(SEGMENT_SEASONS_SQL).df(), on="game_id")
    rotation = connection.sql(MISSING_SQL.read_text().format(recent_games=RECENT_GAMES)).df()
    return games, segments, rotation


def frozen_split(games: pd.DataFrame, segments: pd.DataFrame, rotation: pd.DataFrame):
    """The frozen benchmark's training and test games, with missing-player gaps whose player
    values never contain the test season or anything after it."""
    games = before_frozen_end(games)
    before = pd.to_datetime(games["game_date"]) < pd.Timestamp(TEST_FROM)
    test_seasons = set(games.loc[~before, "season"])
    later = test_seasons | {season for season in set(segments["season"]) if test_seasons and season > max(test_seasons)}
    games = with_missing(games, segments, rotation, lambda season: later | {season})
    return games[before.to_numpy()].reset_index(drop=True), games[~before.to_numpy()].reset_index(drop=True)


def card_data(connection: duckdb.DuckDBPyConnection, base: dict, names: dict[int, str]) -> dict:
    """The Who would win card with absences: game_prediction.card_data's ratings, plus who
    missed each team's latest game, and the weights that turn ratings and absences into a
    chance (fit on every game, each season's player values fit without that season). The
    track record is this rule's own, from the frozen 2025-26 split."""
    games, segments, rotation = load(connection)
    train, test = frozen_split(games, segments, rotation)
    if len(test):
        held_out = 1 / (1 + np.exp(-ladder(train, test)["+ out last game"]))
        base = {**base, "test_season": str(test["season"].iloc[0]), "test_season_games": len(test),
                "test_accuracy": float(np.mean((held_out >= 0.5) == (test["home_won"].to_numpy() == 1))),
                "calibration": calibration(held_out, test["home_won"].to_numpy())}

    everything = with_missing(games, segments, rotation, lambda season: {season})
    k_games, prior_weight = fit_rating_weights(everything)
    columns = np.hstack([rating_gap(everything, k_games, prior_weight).reshape(-1, 1),
                         everything[[f"last_{term}_gap" for term in TERMS]].to_numpy()])
    fit = LogisticRegression(C=1e6).fit(columns, everything["home_won"])

    now = connection.sql(MISSING_NOW_SQL.read_text().format(recent_games=RECENT_GAMES)).df()
    values = values_without(segments, set())
    missing = {}
    for team, group in now[~now["played_last_game"]].groupby("team"):
        share = group["usual_minutes"] / 48
        missing[team] = {
            "value": float((group["person_id"].map(values).fillna(0.0) * share).sum()),
            "minutes": float(share.sum()),
            "players": [{"name": names.get(person, "A player"), "minutes": round(float(minutes))}
                        for person, minutes in zip(group["person_id"], group["usual_minutes"])],
        }
    return {**base, "home_edge": float(fit.intercept_[0]), "slope": float(fit.coef_[0, 0]),
            "missing_weights": {"value": float(fit.coef_[0, 1]), "minutes": float(fit.coef_[0, 2])},
            "missing": missing}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    args = parser.parse_args()
    with duckdb.connect(str(args.database), read_only=True) as connection:
        train, test = frozen_split(*load(connection))
    result = ladder(train, test)
    labels, game_ids = test["home_won"].to_numpy(), test["game_id"].to_numpy()
    losses = {name: row_log_loss(labels, result[name]) for name in LADDER}
    rng = np.random.default_rng(124)

    print(f"\nfit on {len(train):,} games before {TEST_FROM}, scored on {len(test):,} games")
    rows = []
    for below, name in zip([None, *LADDER][:-1], LADDER):
        line = f"  {name:16s} log loss {losses[name].mean():.4f}  accuracy {np.mean((result[name] > 0) == (labels == 1)):.1%}"
        if below:
            gain = 1 - losses[name].sum() / losses[below].sum()
            low, high = np.percentile(bootstrap_improvement(game_ids, losses[below], losses[name], rng), [2.5, 97.5])
            line += f"   vs {below:16s} {gain:+.2%} ({low:+.2%} to {high:+.2%})  {verdict(low, high)}"
            rows.append({
                "date": datetime.date.today().isoformat(), "commit": commit_id(), "task": "game winner, missing players",
                "model": f"ratings {name}", "log_loss": losses[name].mean(), "compared_with": below,
                "gain": gain, "low": low, "high": high, "verdict": verdict(low, high),
                "test_from": TEST_FROM, "test_games": len(test), "test_rows": len(test),
            })
        print(line)
    for name, coefficients in result["coefficients"].items():
        print(f"  {name} coefficients (log-odds per unit gap): "
              + ", ".join(f"{term} {value:+.3f}" for term, value in coefficients.items()))

    pd.DataFrame(rows).to_csv(RESULTS_PATH, mode="a", header=False, index=False, float_format="%.6g")
    print(f"\nappended to {RESULTS_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
