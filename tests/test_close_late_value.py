import numpy as np
import pandas as pd
import pytest

from coachmodel.close_late_value import bootstrap_slopes, held_out_lineup_edge, moments_sql, slopes_by_moment
from coachmodel.player_value import design, players_in


def synthetic(close_late_multiplier, rng):
    """20 players with known values and random lineups; in close-late segments every
    player's value counts close_late_multiplier times as much."""
    true = rng.normal(0, 5, 20)
    rows = []
    for game in range(1500):
        for segment in range(10):
            players = rng.permutation(20)[:10]
            home, away = sorted(players[:5]), sorted(players[5:])
            moment = "close, last 6 minutes" if segment >= 8 else "close, earlier"
            scale = close_late_multiplier if moment == "close, last 6 minutes" else 1.0
            margin = scale * (true[home].sum() - true[away].sum()) * 2 / 48 + rng.normal(0, 2.6 * np.sqrt(2))
            rows.append({"game_id": game, "moment": moment, "minutes": 2.0, "home_points": max(margin, 0),
                         "away_points": max(-margin, 0), "home_players": home, "away_players": away})
    segments = pd.DataFrame(rows)
    close_late = (segments["moment"] == "close, last 6 minutes").to_numpy()
    _, margin, weights = design(segments, players_in(segments))
    edge = held_out_lineup_edge(segments, fit_on=~close_late, alpha=100)
    return pd.DataFrame({"game_id": segments["game_id"], "moment": segments["moment"],
                         "edge": edge, "margin": margin, "weight": weights})


@pytest.mark.parametrize("multiplier, expected_low, expected_high", [(1.0, 0.8, 1.2), (2.0, 1.6, 2.4)])
def test_ratio_of_slopes_recovers_how_much_more_lineups_matter_late(multiplier, expected_low, expected_high):
    table = synthetic(multiplier, np.random.default_rng(int(multiplier)))
    slopes = slopes_by_moment(table)
    ratio = slopes["close, last 6 minutes"] / slopes["close, earlier"]
    assert expected_low < ratio < expected_high
    draws = bootstrap_slopes(table, np.random.default_rng(0), draws=200)
    low, high = (draws["close, last 6 minutes"] / draws["close, earlier"]).quantile([0.025, 0.975])
    assert low < multiplier < high


def test_segments_are_labeled_by_the_pages_close_game(database):
    segments = database.sql(moments_sql()).df()
    assert segments["moment"].notna().all()
    close_late = segments[segments["moment"] == "close, last 6 minutes"]
    assert len(close_late) > 0
    assert close_late["seg_from"].between(42 * 60, 48 * 60 - 1).all()
    assert (close_late["home_margin_at_start"].abs() <= 5).all()
    overtime = segments[segments["moment"] == "overtime"]
    assert (overtime["seg_from"] >= 48 * 60).all()
