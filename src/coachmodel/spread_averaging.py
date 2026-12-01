"""Coach effects averaged over the prior spreads, for every game.

The page fits each model at one pair of spreads (tau_coach, tau_stint). A full Bayesian
fit (coachmodel.bayes_check) also averages over how unsure those spreads are, which
widens a coach's Usual habit range most when the data barely separate him from his team.
Sampling takes hours on all substitution games, so this does the averaging on a grid:
  1. fit the model at each (tau_coach, tau_stint) on a log-spaced grid;
  2. weight each fit by its evidence (coach_effects.log_evidence) times the same
     half-normal(0, 1) prior bayes_check uses, on log-tau steps;
  3. combine the coach effects as a mixture: mean = sum w m, variance = sum w (s^2 + m^2) - mean^2,
     with s each fit's game-clustered standard error (the page's Usual habit error).
On timeouts it is checked against the sampled fit; on substitutions it answers, for all
games, how many "A real habit" calls survive once the spreads' uncertainty is counted.

Usage:
    python -m coachmodel.spread_averaging --task timeout
"""

import argparse
from itertools import product
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from coachmodel.baseline import TASKS
from coachmodel.build_db import DATABASE_PATH, REPO_ROOT
from coachmodel.coach_effects import (
    CHOSEN_TAUS, LEVEL_COLUMNS, GroupEffects, coach_standard_errors, fit_on_all_games, log_evidence,
)

COACH_GRID = [0.12, 0.16, 0.2, 0.25, 0.32, 0.4]
STINT_GRID = [0.06, 0.09, 0.125, 0.17, 0.23, 0.3]
HALF_NORMAL_SCALE = 1.0  # as in bayes_check
RESULTS_PATH = REPO_ROOT / "reports" / "spread_averaging_{task}.csv"


def log_prior(taus: dict[str, float], levels) -> float:
    """Half-normal on each averaged tau, per step in log tau (hence + log tau)."""
    return float(sum(-taus[level] ** 2 / (2 * HALF_NORMAL_SCALE ** 2) + np.log(taus[level]) for level in levels))


def grid_fits(rows, offset, labels, taus_fixed, grid, verbose: bool = True) -> list[dict]:
    """One entry per grid point: its spreads, log weight, and each coach's effect and
    game-clustered standard error."""
    columns = {level: LEVEL_COLUMNS[level] for level in taus_fixed}
    fits, previous = [], None
    for values in product(*grid.values()):
        taus = {**taus_fixed, **dict(zip(grid, values))}
        # Neighboring grid points have nearly the same effects: start from the last fit.
        model = previous = GroupEffects(rows, columns).fit(offset, labels, rows, taus, start=previous)
        fits.append({
            "taus": taus,
            "log_weight": log_evidence(model, rows, offset, labels, taus) + log_prior(taus, grid),
            "effect": pd.Series(model.effects["coach"]),
            "error": coach_standard_errors(model, rows, offset, labels, taus, "clustered"),
        })
        if verbose:
            print(f"  {values}: log weight {fits[-1]['log_weight']:.1f}", flush=True)
    return fits


def mixture(fits: list[dict]) -> tuple[pd.DataFrame, pd.Series]:
    """Each coach's averaged effect and standard deviation, and the weight of each grid point."""
    log_weights = np.array([fit["log_weight"] for fit in fits])
    weights = np.exp(log_weights - log_weights.max())
    weights /= weights.sum()
    effects = pd.concat([fit["effect"] for fit in fits], axis=1).to_numpy()
    errors = pd.concat([fit["error"] for fit in fits], axis=1).to_numpy()
    mean = effects @ weights
    variance = (errors ** 2 + effects ** 2) @ weights - mean ** 2
    table = pd.DataFrame({"mean": mean, "sd": np.sqrt(variance)}, index=fits[0]["effect"].index)
    labels = [tuple(round(fit["taus"][level], 3) for level in ("coach", "stint")) for fit in fits]
    return table, pd.Series(weights, index=labels)


def averaged_coach_effects(model: GroupEffects, rows, offset, labels, taus) -> pd.DataFrame:
    """Each coach's spread-averaged effect ("mean") and standard deviation ("sd"), and how
    far the mean sits from this model's effect ("shift"): what the page's Usual habit
    range is built from."""
    fits = grid_fits(rows, offset, labels, taus, {"coach": COACH_GRID, "stint": STINT_GRID}, verbose=False)
    averaged, _ = mixture(fits)
    averaged["shift"] = averaged["mean"] - pd.Series(model.effects["coach"]).reindex(averaged.index)
    return averaged


def main() -> None:
    from coachmodel.scout_report import MIN_GAMES  # the page module imports this one
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", choices=sorted(TASKS), default="timeout")
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    args = parser.parse_args()
    task_name, task = args.task, TASKS[args.task]

    with duckdb.connect(str(args.database), read_only=True) as connection:
        model, rows, offset = fit_on_all_games(connection, task_name)
    labels = rows[task.label].to_numpy()
    taus = CHOSEN_TAUS[task_name]
    page = pd.DataFrame({"page effect": pd.Series(model.effects["coach"]),
                         "page sd": coach_standard_errors(model, rows, offset, labels, taus, "clustered")})
    print(f"{task_name}: {len(rows):,} decisions; {len(COACH_GRID) * len(STINT_GRID)} grid fits")
    fits = grid_fits(rows, offset, labels, taus, {"coach": COACH_GRID, "stint": STINT_GRID})
    averaged, weights = mixture(fits)

    games = rows.groupby("coach_name")["game_id"].nunique()
    table = page.join(averaged.add_prefix("averaged ")).assign(games=games)
    table["sd ratio"] = table["averaged sd"] / table["page sd"]
    table["page says real"] = table["page effect"].abs() > 1.96 * table["page sd"]
    table["averaged says real"] = table["averaged mean"].abs() > 1.96 * table["averaged sd"]
    shown = table[table["games"] >= MIN_GAMES]
    path = Path(str(RESULTS_PATH).format(task=task_name))
    table.to_csv(path, index_label="coach")

    print(f"\nweight by grid point (coach, stint), the five largest:\n{weights.sort_values(ascending=False).head(5).round(3).to_string()}")
    print(f"\ncoaches on the page ({len(shown)}): averaged sd / the page's sd median {shown['sd ratio'].median():.2f}, "
          f"range {shown['sd ratio'].min():.2f} to {shown['sd ratio'].max():.2f}")
    flips = shown[shown["page says real"] != shown["averaged says real"]]
    print(f"'A real habit': page {int(shown['page says real'].sum())}, averaged {int(shown['averaged says real'].sum())}; "
          f"calls that change: {', '.join(flips.index) if len(flips) else 'none'}")
    sampled = REPO_ROOT / "reports" / f"bayes_check_{task_name}.csv"
    if task_name == "timeout" and sampled.exists():
        mcmc = pd.read_csv(sampled, index_col="coach")
        mcmc_sd = mcmc["posterior sd"] * mcmc["page sd"] / mcmc["laplace sd"]  # clustered, as on the page
        agreement = (table["averaged sd"] / mcmc_sd).reindex(shown.index)
        print(f"against the sampled fit (bayes_check): averaged sd / sampled sd median {agreement.median():.2f}, "
              f"range {agreement.min():.2f} to {agreement.max():.2f}")
    print(f"per-coach table saved to {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
