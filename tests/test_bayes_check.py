import numpy as np
import pandas as pd
import pytest

from coachmodel.bayes_check import problem_from_rows, ridge_move, sample, split_r_hat
from coachmodel.coach_effects import GroupEffects, coach_standard_errors

TAUS = {"coach": 0.3, "stint": 0.15}


def synthetic(rng, coaches=30):
    """Coaches with one or two team stints and known effects; 1,500 decisions per stint."""
    rows = []
    coach_effect = rng.normal(0, TAUS["coach"], coaches)
    for coach in range(coaches):
        for team in range(1 + coach % 2):
            rows.append(pd.DataFrame({"coach_name": f"C{coach:02d}", "stint": f"C{coach:02d} T{team}",
                                      "game_id": rng.integers(0, 500, 1500) + 1000 * coach,
                                      "true_coach": coach_effect[coach],
                                      "true": coach_effect[coach] + rng.normal(0, TAUS["stint"])}))
    rows = pd.concat(rows, ignore_index=True)
    offset = rng.normal(-2.5, 1, len(rows))
    labels = (rng.random(len(rows)) < 1 / (1 + np.exp(-(offset + rows["true"])))).astype(float)
    return rows, offset, labels


def test_ridge_move_never_changes_a_prediction():
    rng = np.random.default_rng(0)
    rows, offset, labels = synthetic(rng, coaches=6)
    problem, _, _ = problem_from_rows(rows, offset, labels)
    coach, stint = rng.normal(0, 0.3, problem.coaches), rng.normal(0, 0.1, problem.stints)
    moved_coach, moved_stint = ridge_move(coach, stint, problem, 0.3, 0.15, rng)
    assert not np.allclose(moved_coach, coach)
    assert np.allclose(moved_coach[problem.coach_of_row] + moved_stint[problem.stint_of_row],
                       coach[problem.coach_of_row] + stint[problem.stint_of_row])


def test_with_plenty_of_data_the_posterior_matches_laplace():
    rng = np.random.default_rng(1)
    rows, offset, labels = synthetic(rng)
    model = GroupEffects(rows, {"coach": "coach_name", "stint": "stint"}).fit(offset, labels, rows, TAUS)
    laplace = coach_standard_errors(model, rows, offset, labels, TAUS, "joint")
    problem, coach_names, stint_names = problem_from_rows(rows, offset, labels)
    start = (np.array([model.effects["coach"][n] for n in coach_names]),
             np.array([model.effects["stint"][n] for n in stint_names]))
    chains = [sample(problem, *start, (TAUS["coach"], TAUS["stint"]), np.random.default_rng(seed),
                     sweeps=2000, warm_up=500) for seed in (2, 3)]
    draws = np.stack([chain["coach"] for chain in chains])
    assert split_r_hat(draws).max() < 1.1
    ratio = draws.std(axis=(0, 1)) / laplace.reindex(coach_names).to_numpy()
    assert np.median(ratio) == pytest.approx(1.0, abs=0.15)
    # The data pin down each coach-team total (coach + stint); how it splits between the
    # two leans on the spreads, which the full fit treats as unknown, so only the total is
    # compared with the fixed-spread peak.
    totals = np.concatenate([chain["coach"][:, problem.coach_of_stint] + chain["stint"] for chain in chains])
    gap = np.abs(totals.mean(axis=0) - (start[0][problem.coach_of_stint] + start[1]))
    assert (gap < 0.75 * totals.std(axis=0)).all()  # within a fraction of each total's own uncertainty
    # The spread of the 30 coaches actually drawn, not the 0.3 they were drawn from.
    drawn_spread = np.sqrt(np.mean(rows.groupby("coach_name")["true_coach"].first() ** 2))
    tau_coach = np.concatenate([chain["tau"][:, 0] for chain in chains])
    assert np.percentile(tau_coach, 2.5) < drawn_spread < np.percentile(tau_coach, 97.5)


def test_r_hat_flags_chains_that_disagree():
    rng = np.random.default_rng(4)
    agree = rng.normal(0, 1, (2, 1000, 3))
    disagree = agree + np.array([0.0, 2.0])[:, None, None]
    assert split_r_hat(agree).max() < 1.02 and split_r_hat(disagree).min() > 1.5


def test_player_effects_are_sampled_as_a_third_level():
    # Substitutions add a player effect, updated as its own block. The chains should agree,
    # find each player's true effect, and keep each coach-team total where the fit puts it.
    rng = np.random.default_rng(5)
    rows, offset, labels = synthetic(rng, coaches=20)
    player_effect = rng.normal(0, 0.4, 60)
    rows["person_id"] = rng.integers(0, 60, len(rows))
    labels = (rng.random(len(rows)) < 1 / (1 + np.exp(-(offset + rows["true"] + player_effect[rows["person_id"]]))))
    labels = labels.astype(float)
    taus = {**TAUS, "player": 0.4}
    columns = {"coach": "coach_name", "stint": "stint", "player": "person_id"}
    model = GroupEffects(rows, columns).fit(offset, labels, rows, taus)
    problem, coach_names, stint_names, player_names = problem_from_rows(rows, offset, labels, with_players=True)
    assert problem.players == 60
    starts = [np.array([model.effects[level][n] for n in names])
              for level, names in [("coach", coach_names), ("stint", stint_names), ("player", player_names)]]
    chains = [sample(problem, starts[0], starts[1], (0.3, 0.15, 0.4), np.random.default_rng(seed),
                     sweeps=1500, warm_up=400, start_player=starts[2]) for seed in (6, 7)]
    assert chains[0]["tau"].shape[1] == 3
    assert split_r_hat(np.stack([chain["coach"] for chain in chains])).max() < 1.15
    # Players are found (up to a shift shared with the coach-team totals).
    found = np.mean([chain["player"].mean(axis=0) for chain in chains], axis=0)
    assert np.corrcoef(found, player_effect[np.array(player_names)])[0, 1] > 0.9
    totals = np.concatenate([chain["coach"][:, problem.coach_of_stint] + chain["stint"] for chain in chains])
    gap = np.abs(totals.mean(axis=0) - (starts[0][problem.coach_of_stint] + starts[1]))
    assert (gap < totals.std(axis=0)).all()
