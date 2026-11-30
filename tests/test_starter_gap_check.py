import numpy as np
import pandas as pd
import pytest

from coachmodel.player_value import SEGMENTS_SQL
from coachmodel.starter_gap_check import STARTERS_SQL, game_sums, slope_from_sums, within_game_slope


def test_within_game_slope_ignores_each_games_own_level_and_matches_the_fast_sums():
    # Games where a team fields more starters on average are also games it leads by more
    # (10 points per starter of game average), so a slope pooled across games is far
    # too big; within each game the true gap is 2.
    rng = np.random.default_rng(0)
    games = np.repeat(np.arange(400), 20)
    game_average = rng.integers(-2, 3, 400)[games]
    difference = game_average + rng.integers(-1, 2, len(games))
    table = pd.DataFrame({"game_id": games, "starter_difference": difference, "weight": rng.uniform(0.5, 2, len(games)),
                          "margin": 10.0 * game_average + 2.0 * difference + rng.normal(0, 5, len(games))})
    pooled = np.polyfit(table["starter_difference"], table["margin"], 1)[0]
    assert pooled > 6
    assert within_game_slope(table, "margin") == pytest.approx(2.0, abs=0.3)
    assert slope_from_sums(game_sums(table, ["margin"]), "margin") == pytest.approx(within_game_slope(table, "margin"))


def test_tip_off_lineups_have_five_starters_a_side(database):
    segments = database.sql(STARTERS_SQL.format(segments=SEGMENTS_SQL.read_text())).df()
    assert segments["home_starters"].between(0, 5).all() and segments["away_starters"].between(0, 5).all()
    first = segments.sort_values("seg_from").groupby("game_id").head(1)
    assert (first["home_starters"] == 5).all() and (first["away_starters"] == 5).all()
