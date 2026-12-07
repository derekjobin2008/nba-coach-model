"""The season-swing check on made-up coach-seasons, where the truth is known."""

import numpy as np
import pandas as pd
import pytest

from coachmodel.coach_effects import SEASON_DRIFT_SD
from coachmodel.season_check import at_least, departure_summary, half_disagreement, raw_departures, robust_spread

DRIFT_SD = 0.1


def made_up_seasons(true_drift_sd: float, seed: int, count: int = 3000) -> pd.DataFrame:
    """Fitted departures the way the season-weighted model makes them: the raw estimate
    shrunk toward 0, divided by the graph's standard error."""
    rng = np.random.default_rng(seed)
    information = rng.uniform(20, 1000, count)  # some seasons thin enough that shrinking matters
    truth = rng.normal(0, true_drift_sd, count)
    raw = truth + rng.normal(0, 1 / np.sqrt(information))
    precision = information + 1 / DRIFT_SD**2
    fitted = raw * information / precision
    return pd.DataFrame({"z": fitted * np.sqrt(precision), "information": information})


@pytest.mark.parametrize("seed", range(5))
def test_coaches_who_never_change_do_not_pass(seed):
    summary = departure_summary(made_up_seasons(0.0, seed), DRIFT_SD)
    assert abs(summary["clear"] - summary["by_chance"]) < 3 * np.sqrt(summary["by_chance"])
    assert summary["p_value"] > 0.001


def test_coaches_who_really_drift_pass():
    summary = departure_summary(made_up_seasons(DRIFT_SD, 0), DRIFT_SD)
    assert summary["clear"] > 2 * summary["by_chance"] and summary["p_value"] < 1e-6


def test_the_tail_probability_matches_a_binomial():
    assert at_least(2, np.full(3, 0.5)) == pytest.approx(0.5)
    assert at_least(0, np.full(4, 0.3)) == pytest.approx(1.0)


def test_halves_that_disagree_more_than_their_ranges_allow_show_a_wider_spread():
    rng = np.random.default_rng(3)
    information = pd.Series(rng.uniform(200, 2000, 2000))
    truth = rng.normal(0, 0.1, 2000)

    def half(noise_scale):
        raw = truth + rng.normal(0, noise_scale / np.sqrt(information))
        return pd.DataFrame({"raw": raw, "variance": 1 / information})

    honest = half_disagreement(half(1.0), half(1.0))
    too_narrow = half_disagreement(half(1.3), half(1.3))
    assert robust_spread(honest) == pytest.approx(1.0, abs=0.06)
    assert robust_spread(too_narrow) == pytest.approx(1.3, abs=0.08)


def test_raw_departures_undo_the_shrinkage():
    information, drift = 900.0, SEASON_DRIFT_SD["timeout"]
    precision = information + 1 / drift**2
    fitted = 0.2 * information / precision  # a raw departure of 0.2, shrunk
    table = pd.DataFrame({"z": [fitted * np.sqrt(precision)], "information": [information]})
    assert raw_departures(table, "timeout")["raw"].iloc[0] == pytest.approx(0.2)
