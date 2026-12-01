import numpy as np
import pandas as pd

from coachmodel.game_prediction import FEATURES_SQL, LADDER, predictions, record_edge, score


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
                     "home_previous_season_margin": home, "away_previous_season_margin": away})
    games = pd.DataFrame(rows)
    train, test = games.iloc[:2000].reset_index(drop=True), games.iloc[2000:].reset_index(drop=True)
    table = score(test, predictions(train, test), np.random.default_rng(0)).set_index("model")
    assert list(table.index) == LADDER
    assert table.loc["team ratings", "accuracy"] > table.loc["home team wins", "accuracy"] + 0.05
    assert table.loc["team ratings", "verdict"] == "better"
