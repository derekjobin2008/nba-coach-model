"""The split-half style check finds a link that is there, misses one that is not, and corrects
for half-data noise (on made-up coaches whose true habits are known)."""

import numpy as np
import pytest

from coachmodel.style_check import style_summary


def made_up_coaches(true_correlation: float, noise: float, coaches: int = 300, seed: int = 0):
    rng = np.random.default_rng(seed)
    timeout_habit = rng.normal(size=coaches)
    substitution_habit = true_correlation * timeout_habit + np.sqrt(1 - true_correlation ** 2) * rng.normal(size=coaches)
    halves = lambda habit: (habit + noise * rng.normal(size=coaches), habit + noise * rng.normal(size=coaches))
    return halves(timeout_habit), halves(substitution_habit)


def test_a_real_link_is_found_and_corrected_back_to_its_true_size():
    timeouts, substitutions = made_up_coaches(0.6, noise=1.0)
    summary = style_summary(timeouts, substitutions, np.random.default_rng(1))
    assert summary["p_value"] < 0.001
    assert summary["cross_half"] == pytest.approx(0.3, abs=0.1)  # halved by each half's noise
    assert summary["timeout_reliability"] == pytest.approx(0.5, abs=0.1)
    assert summary["true_habits_low"] < 0.6 < summary["true_habits_high"]


def test_shared_noise_shows_in_the_same_half_but_not_across_halves():
    # Unrelated habits measured on the same games: noise shared by both numbers in a half.
    rng = np.random.default_rng(2)
    coaches = 300
    shared = [rng.normal(size=coaches) for _ in range(2)]
    timeouts = tuple(rng.normal(size=coaches) + shared[half] for half in range(2))
    substitutions = tuple(rng.normal(size=coaches) + shared[half] for half in range(2))
    summary = style_summary(timeouts, substitutions, np.random.default_rng(3))
    assert summary["same_half"] > 0.4  # looks linked when both come from the same games
    assert summary["p_value"] > 0.05  # but not across halves
