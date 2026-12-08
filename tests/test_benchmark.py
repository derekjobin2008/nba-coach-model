"""The model benchmark: its verdict rule, its scoring, and the pass line on recorded results."""

import numpy as np
import pandas as pd
import pytest

from coachmodel.baseline import TASKS, split_by_date
from coachmodel.benchmark import (
    LADDER, RESULTS_PATH, TEST_FROM, carry_over_slope, ladder_log_odds, previous_season_effect, score_ladder, verdict,
)
from coachmodel.coach_effects import load_task_rows


def test_a_gain_whose_range_includes_zero_is_no_measurable_difference():
    assert verdict(0.0006, 0.0016) == "better"
    assert verdict(-0.00007, 0.0009) == "no measurable difference"  # +0.04% with this range is not a help
    assert verdict(-0.002, -0.001) == "worse"


def synthetic_test_rows(rng, games=300, rows_per_game=40):
    """Rows whose true chance is known, so a model that knows it must beat one that does not."""
    truth = rng.uniform(0.02, 0.4, games * rows_per_game)
    return (pd.DataFrame({"game_id": np.repeat(np.arange(games), rows_per_game),
                          "called_timeout": (rng.random(len(truth)) < truth).astype(int)}),
            np.log(truth / (1 - truth)))


def test_a_model_that_knows_more_is_better_and_a_copy_is_no_different():
    rng = np.random.default_rng(3)
    test, true_log_odds = synthetic_test_rows(rng)
    flat = np.full(len(test), np.log(test["called_timeout"].mean() / (1 - test["called_timeout"].mean())))
    noisy = true_log_odds + rng.normal(0, 1.0, len(test))
    predictions = {"league-wide rate": flat, "coach average": flat, "league model": noisy,
                   "coach model": true_log_odds, "season-weighted": true_log_odds, "carry-over": true_log_odds}
    table = score_ladder(test, predictions, "called_timeout", np.random.default_rng(0)).set_index("model")
    assert list(table.index) == LADDER
    assert table.loc["coach model", "verdict"] == "better"  # the truth beats a noisy guess
    assert table.loc["season-weighted", "verdict"] == "no measurable difference"  # an exact copy
    assert table.loc["coach average", "gain"] == 0


def test_carry_over_reads_last_seasons_effect_and_its_slope():
    effects = {"A 2023-24": 0.2, "A 2024-25": 0.1, "B 2023-24": -0.4, "B 2024-25": -0.2, "C 2022-23": 0.3}
    assert carry_over_slope(effects) == pytest.approx(0.5)  # C has no next season, so no pair
    test = pd.DataFrame({"coach_name": ["A", "B", "C"], "season": ["2025-26", "2024-25", "2025-26"]})
    assert list(previous_season_effect(effects, test)) == [0.1, -0.4, 0.0]  # C skipped a season


def test_every_rung_fits_and_predicts_on_the_fixture_games(database):
    rows = load_task_rows(database, TASKS["timeout"])
    train, test = (part.reset_index(drop=True) for part in split_by_date(rows, "2024-10-01"))
    assert len(train) and len(test)
    predictions = ladder_log_odds(train, test, "timeout")
    assert list(predictions) == LADDER
    assert all(np.isfinite(values).all() and len(values) == len(test) for values in predictions.values())


recorded = pytest.mark.skipif(not RESULTS_PATH.exists(), reason="no benchmark results recorded yet")


@recorded
def test_every_recorded_run_used_the_same_frozen_test():
    # A model that only looks better because the test games changed would show up here.
    results = pd.read_csv(RESULTS_PATH)
    assert set(results["test_from"]) == {TEST_FROM}
    assert results.groupby("task")[["test_games", "test_rows"]].nunique().max().max() == 1


@recorded
def test_the_latest_coach_model_beats_the_league_model():
    results = pd.read_csv(RESULTS_PATH)
    for task, runs in results[results["task"].isin(["timeout", "substitution"])].groupby("task"):
        latest = runs[(runs["date"] == runs["date"].iloc[-1]) & (runs["commit"] == runs["commit"].iloc[-1])]
        coach_model = latest.set_index("model").loc["coach model"]
        assert coach_model["compared_with"] == "league model"
        assert coach_model["verdict"] == "better", f"{task}: coach model gain {coach_model['gain']:+.3%}"


RANGE_RESULTS = RESULTS_PATH.with_name("range_check.csv")


@pytest.mark.skipif(not RANGE_RESULTS.exists(), reason="no range check recorded yet")
def test_the_pages_95_percent_ranges_contain_about_95_percent_of_next_seasons():
    # 90% to 99%: with about 100 to 150 coach-seasons, an honest 95% range lands within
    # about 4 points of 95% by chance alone (two binomial standard deviations).
    results = pd.read_csv(RANGE_RESULTS)
    for task, runs in results.groupby("task"):
        latest = runs.iloc[-1]
        assert 0.90 <= latest["inside_95_range"] <= 0.99, f"{task}: {latest['inside_95_range']:.0%} inside"


@recorded
def test_team_ratings_beat_the_better_record_at_calling_games():
    # Derek's done line for game prediction (2026-11-30): predicting each 2025-26 game from
    # earlier games only, team ratings beat "the better record wins" with a range above zero.
    results = pd.read_csv(RESULTS_PATH)
    runs = results[results["task"] == "game winner"]
    assert len(runs) > 0, "run python -m coachmodel.game_prediction"
    latest = runs[(runs["date"] == runs["date"].iloc[-1]) & (runs["commit"] == runs["commit"].iloc[-1])]
    ratings = latest.set_index("model").loc["team ratings"]
    assert ratings["compared_with"] == "better record wins"
    assert ratings["verdict"] == "better", f"team ratings gain {ratings['gain']:+.2%}"



def test_who_sat_out_last_game_improves_win_calls():
    # Measured 2026-12-07 before any page change: rotation players who missed their team's
    # previous game (no injury report needed) improve team ratings with a range above zero.
    results = pd.read_csv(RESULTS_PATH)
    runs = results[results["task"] == "game winner, missing players"]
    assert len(runs) > 0, "run python -m coachmodel.missing_players"
    latest = runs[(runs["date"] == runs["date"].iloc[-1]) & (runs["commit"] == runs["commit"].iloc[-1])]
    row = latest.set_index("model").loc["ratings + out last game"]
    assert row["compared_with"] == "team ratings"
    assert row["verdict"] == "better", f"out-last-game gain {row['gain']:+.2%}"


def test_this_seasons_games_never_join_the_frozen_2025_26_test():
    from coachmodel.baseline import before_frozen_end
    from coachmodel.benchmark import TEST_FROM

    games = pd.DataFrame({"game_date": pd.to_datetime(["2025-04-10", "2025-10-22", "2026-04-12", "2026-10-20"])})
    kept = before_frozen_end(games)["game_date"].dt.strftime("%Y-%m-%d").tolist()
    assert kept == ["2025-04-10", "2025-10-22", "2026-04-12"] and TEST_FROM == "2025-10-01"
