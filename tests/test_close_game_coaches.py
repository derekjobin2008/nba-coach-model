import numpy as np
import pandas as pd
from scipy.special import expit

from coachmodel.close_game_coaches import cross_validated_tau, fit


def made_up_finishes(effect_spread: float, games: int = 6000, seed: int = 0):
    """Close finishes between 30 coaches, each with a true effect drawn with this spread."""
    rng = np.random.default_rng(seed)
    coaches = [f"coach {i}" for i in range(30)]
    true = pd.Series(rng.normal(0, effect_spread, len(coaches)), index=coaches)
    pairs = rng.choice(len(coaches), (games, 2), replace=True)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    frame = pd.DataFrame({"home_coach": [coaches[i] for i in pairs[:, 0]],
                          "away_coach": [coaches[i] for i in pairs[:, 1]]})
    offset = rng.normal(0.1, 1.0, len(frame))
    log_odds = offset + true[frame["home_coach"]].to_numpy() - true[frame["away_coach"]].to_numpy()
    frame["home_won"] = (rng.random(len(frame)) < expit(log_odds)).astype(int)
    return frame, offset, true


def test_real_coach_effects_are_found_and_ranked():
    frame, offset, true = made_up_finishes(0.5)
    tau, _ = cross_validated_tau(frame, offset, np.random.default_rng(1))
    assert tau >= 0.2
    effects = fit(frame, offset, tau).reindex(true.index)
    assert np.corrcoef(effects, true)[0, 1] > 0.8


def test_no_coach_effects_means_no_spread_is_chosen():
    frame, offset, _ = made_up_finishes(0.0)
    tau, losses = cross_validated_tau(frame, offset, np.random.default_rng(1))
    assert tau <= 0.05 and losses.iloc[0] <= losses.iloc[-1]
