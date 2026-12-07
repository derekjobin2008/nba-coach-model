import numpy as np
import pandas as pd

from coachmodel.game_prediction import FEATURES_SQL, LADDER, predictions, record_edge, rest_features, score


def test_records_compare_win_shares_and_opening_night_is_level():
    games = pd.DataFrame({"home_wins_before": [3, 1, 0, 2], "home_games_before": [4, 4, 0, 4],
                          "away_wins_before": [1, 3, 0, 2], "away_games_before": [4, 4, 3, 4]})
    assert record_edge(games).tolist() == [1, -1, 0, 0]


def test_pregame_rows_only_know_earlier_games(database):
    games = database.sql(FEATURES_SQL.read_text()).df()
    # Pacers at Knicks (Oct 2024) is Indiana's first fixture game of 2024-25: nothing before it.
    first = games[games["game_id"] == "0022400081"].iloc[0]
    assert first["home_games_before"] == 0 and first["away_games_before"] == 0
    # Later the same season Indiana has one game behind it, and its result counts.
    later = games[games["game_id"] == "0022401189"].iloc[0]
    knicks_game = games[games["game_id"] == "0022400081"].iloc[0]
    indiana_won_first = int(knicks_game["home_won"] == 0)  # Indiana was the away team
    assert later["away_games_before"] == 1 and later["away_wins_before"] == indiana_won_first
    assert set(games["home_won"]) <= {0, 1}


def test_rest_counts_days_since_the_teams_last_game_this_season(database):
    games = database.sql(FEATURES_SQL.read_text()).df().set_index("game_id")
    # Indiana's first fixture game of 2024-25 has no game before it; its next one counts
    # the days between the two dates.
    assert pd.isna(games.loc["0022400081", "away_days_rest"])
    days = (pd.Timestamp(games.loc["0022401189", "game_date"]) - pd.Timestamp(games.loc["0022400081", "game_date"])).days
    assert games.loc["0022401189", "away_days_rest"] == days


def test_only_the_day_after_a_game_is_a_back_to_back():
    games = pd.DataFrame({"home_days_rest": pd.array([1, 2, None], dtype="Int64"),
                          "away_days_rest": pd.array([None, 1, 3], dtype="Int64")})
    assert rest_features(games).tolist() == [[1, 0], [0, 1], [0, 0]]


def test_better_teams_are_called_better_than_by_coin_flip():
    # Made-up seasons where the real strength shows in point margins: ratings should win
    # most of the games the home edge alone cannot call.
    rng = np.random.default_rng(3)
    rows = []
    for game in range(3000):
        home, away = rng.normal(0, 5, 2)
        played = rng.integers(5, 60)
        margin = 2 + home - away + rng.normal(0, 12)
        rows.append({"game_id": str(game), "home_won": int(margin > 0), "final_home_margin": margin,
                     "home_games_before": played, "away_games_before": played,
                     "home_margin_before": played * (home + rng.normal(0, 2)),
                     "away_margin_before": played * (away + rng.normal(0, 2)),
                     "home_wins_before": int(played * (0.5 + home / 30)), "away_wins_before": int(played * (0.5 + away / 30)),
                     "home_previous_season_margin": home, "away_previous_season_margin": away,
                     "home_days_rest": 2, "away_days_rest": 2})
    games = pd.DataFrame(rows)
    train, test = games.iloc[:2000].reset_index(drop=True), games.iloc[2000:].reset_index(drop=True)
    table = score(test, predictions(train, test), np.random.default_rng(0)).set_index("model")
    assert list(table.index) == LADDER
    assert table.loc["team ratings", "accuracy"] > table.loc["home team wins", "accuracy"] + 0.05
    assert table.loc["team ratings", "verdict"] == "better"


def test_card_data_rates_every_team_and_has_no_track_record_without_a_held_out_season(database):
    from coachmodel.game_prediction import card_data
    data = card_data(database)
    teams = {row[0] for row in database.sql(
        "SELECT home_team FROM games WHERE season_type = 'Regular Season' AND season = '2024-25' "
        "UNION SELECT away_team FROM games WHERE season_type = 'Regular Season' AND season = '2024-25'").fetchall()}
    assert data["season"] == "2024-25" and set(data["ratings"]) == teams
    assert data["calibration"] == [] and data["test_season_games"] == 0 and data["test_accuracy"] is None


def test_calibration_bands_count_every_game_once():
    from coachmodel.game_prediction import calibration
    probability = np.array([0.52, 0.48, 0.7, 0.2, 0.95, 0.05])
    home_won = np.array([1, 1, 0, 0, 1, 1])
    bands = calibration(probability, home_won)
    assert sum(band["games"] for band in bands) == 6
    first = next(band for band in bands if band["low"] == 0.5)
    assert first["games"] == 2 and first["favorite_won"] == 0.5  # home favored and won; away favored and lost
