"""The missing-player terms: who counts as missing, and how much each one costs."""

import pandas as pd
import pytest

from coachmodel.missing_players import add_missing, missing_terms


def test_only_rotation_players_who_sat_out_count_and_rookies_count_as_average():
    rotation = pd.DataFrame({
        "game_id": ["g1"] * 4, "team_id": [1, 1, 1, 2],
        "person_id": [10, 11, 12, 20], "usual_minutes": [36.0, 24.0, 12.0, 30.0],
        "played": [False, True, False, False],
    })
    values = pd.Series({10: 4.0, 11: -2.0, 20: 1.0})  # 12 is a rookie with no value yet
    terms = missing_terms(rotation, values)
    assert terms.loc[("g1", 1), "missing_value"] == pytest.approx(4.0 * 36 / 48 + 0.0)
    assert terms.loc[("g1", 1), "missing_minutes"] == pytest.approx((36 + 12) / 48)
    assert terms.loc[("g1", 2), "missing_value"] == pytest.approx(1.0 * 30 / 48)


def test_the_gap_is_home_minus_away_and_zero_when_nobody_is_missing():
    terms = pd.DataFrame({"missing_value": [3.0], "missing_minutes": [0.75]},
                         index=pd.MultiIndex.from_tuples([("g1", 1)], names=["game_id", "team_id"]))
    games = pd.DataFrame({"game_id": ["g1", "g1b"], "home_team_id": [2, 1], "away_team_id": [1, 2]})
    gaps = add_missing(games, terms).set_index("game_id")
    assert gaps.loc["g1", "missing_value_gap"] == -3.0      # the away team was short
    assert gaps.loc["g1b", "missing_minutes_gap"] == 0.0    # nobody missing in g1b


def test_the_rotation_comes_from_earlier_games_and_remembers_who_sat_out_last_time():
    """Team 1 plays three games. Player 10 plays the first two, sits out the third; player 11
    sits out the second and plays the third. Going into game 3, both are in the rotation,
    10 played the game before and 11 did not."""
    import duckdb

    from coachmodel.missing_players import MISSING_SQL

    connection = duckdb.connect()
    connection.sql("""
        CREATE TABLE games AS SELECT * FROM (VALUES
            ('g1', '2025-26', DATE '2025-10-21', 1, 2, 'Regular Season'),
            ('g2', '2025-26', DATE '2025-10-23', 1, 2, 'Regular Season'),
            ('g3', '2025-26', DATE '2025-10-25', 1, 2, 'Regular Season'))
            AS t(game_id, season, game_date, home_team_id, away_team_id, season_type)
    """)
    connection.sql("""
        CREATE TABLE stints AS SELECT * FROM (VALUES
            ('g1', 1, 10, 0.0, 1800.0), ('g1', 1, 11, 0.0, 600.0),
            ('g2', 1, 10, 0.0, 1200.0),
            ('g3', 1, 11, 0.0, 600.0))
            AS t(game_id, team_id, person_id, start_seconds, end_seconds)
    """)
    rows = connection.sql(MISSING_SQL.read_text().format(recent_games=10)).df()
    game_3 = rows[(rows["game_id"] == "g3") & (rows["team_id"] == 1)].set_index("person_id")
    assert game_3.loc[10, "usual_minutes"] == 25.0            # (30 + 20) / 2 earlier games
    assert game_3.loc[11, "usual_minutes"] == 5.0             # (10 + 0) / 2
    assert not game_3.loc[10, "played"] and game_3.loc[10, "played_previous_game"]
    assert game_3.loc[11, "played"] and not game_3.loc[11, "played_previous_game"]
    assert rows[rows["game_id"] == "g1"].empty                # nobody to miss on opening night


def test_going_into_the_next_game_whoever_sat_out_the_latest_is_listed_and_traded_players_are_not():
    """Team 1 (AAA) has played twice. Player 10 played both; 11 played the first only; 12 played
    the first for team 1, then the second for team 2 (BBB): traded, so not on team 1's list."""
    import duckdb

    from coachmodel.missing_players import MISSING_NOW_SQL

    connection = duckdb.connect()
    connection.sql("""
        CREATE TABLE games AS SELECT * FROM (VALUES
            ('g0', '2025-26', DATE '2026-04-01', 1, 'AAA', 2, 'BBB', 'Regular Season'),
            ('g1', '2026-27', DATE '2026-10-21', 1, 'AAA', 3, 'CCC', 'Regular Season'),
            ('g2', '2026-27', DATE '2026-10-23', 2, 'BBB', 1, 'AAA', 'Regular Season'))
            AS t(game_id, season, game_date, home_team_id, home_team, away_team_id, away_team, season_type)
    """)
    connection.sql("""
        CREATE TABLE stints AS SELECT * FROM (VALUES
            ('g0', 1, 99, 0.0, 2400.0),
            ('g1', 1, 10, 0.0, 1800.0), ('g1', 1, 11, 0.0, 1200.0), ('g1', 1, 12, 0.0, 600.0),
            ('g2', 1, 10, 0.0, 1200.0), ('g2', 2, 12, 0.0, 600.0))
            AS t(game_id, team_id, person_id, start_seconds, end_seconds)
    """)
    rows = connection.sql(MISSING_NOW_SQL.read_text().format(recent_games=10)).df()
    team_1 = rows[rows["team"] == "AAA"].set_index("person_id")
    assert sorted(team_1.index) == [10, 11]                 # 12 was traded, 99 is last season's
    assert team_1.loc[10, "usual_minutes"] == 25.0 and team_1.loc[10, "played_last_game"]
    assert team_1.loc[11, "usual_minutes"] == 10.0 and not team_1.loc[11, "played_last_game"]
    assert rows[rows["team"] == "BBB"].set_index("person_id").loc[12, "played_last_game"]
