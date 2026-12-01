import numpy as np
import pandas as pd
import pytest

from coachmodel.spread_averaging import mixture


def fit(coach_tau, log_weight, effects, errors):
    names = ["A", "B"]
    return {"taus": {"coach": coach_tau, "stint": 0.1}, "log_weight": log_weight,
            "effect": pd.Series(effects, index=names), "error": pd.Series(errors, index=names)}


def test_one_dominant_fit_gives_back_its_own_answer():
    table, weights = mixture([fit(0.2, 0.0, [0.3, -0.1], [0.05, 0.08]), fit(0.4, -50.0, [9.0, 9.0], [1.0, 1.0])])
    assert weights.iloc[0] == pytest.approx(1.0)
    assert table.loc["A", "mean"] == pytest.approx(0.3) and table.loc["A", "sd"] == pytest.approx(0.05)


def test_equal_fits_that_disagree_widen_the_range():
    # Two equally supported spreads put coach A at 0.2 or 0.4, each +-0.1: the mixture is
    # centered at 0.3 with variance 0.1^2 + 0.1^2 (spread of the two centers).
    table, weights = mixture([fit(0.2, 0.0, [0.2, 0.0], [0.1, 0.1]), fit(0.3, 0.0, [0.4, 0.0], [0.1, 0.1])])
    assert np.allclose(weights, 0.5)
    assert table.loc["A", "mean"] == pytest.approx(0.3)
    assert table.loc["A", "sd"] == pytest.approx(np.sqrt(0.1 ** 2 + 0.1 ** 2))
    assert table.loc["B", "sd"] == pytest.approx(0.1)  # agreeing fits add nothing
