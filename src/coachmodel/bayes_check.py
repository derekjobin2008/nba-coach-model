"""Full Bayesian check of the coach effects behind the page's ranges.

The page's ranges come from a Laplace approximation with the prior spreads (tau_coach,
tau_stint) held fixed (CHOSEN_TAUS). A full Bayesian fit also treats the spreads as
unknown, so the ranges can come out wider. This samples the same model,
    log-odds = pooled log-odds + coach[c] + stint[c, team]
    coach ~ Normal(0, tau_coach^2), stint ~ Normal(0, tau_stint^2), each tau ~ half-Normal(0, 1)
by Markov chain Monte Carlo (Metropolis within Gibbs):
  - every coach effect at once (they are independent given the stints), then every stint;
  - an exact move along the direction the data cannot see: a coach up by d and all his
    stints down by d leaves every prediction unchanged, so d is drawn from the priors alone
    (without it the chain crawls along that ridge);
  - each tau by a random walk on its log.

Pass line (set before the results were seen): for every coach shown on the page, the
posterior standard deviation is within 10% of the Laplace joint standard error. With the
cross-validated spreads (0.2, 0.1) it failed, 1.32x as wide, which is why CHOSEN_TAUS now
come from the evidence (coach_effects.evidence_taus). The page
adds a game-clustered correction on top of the joint error; that part is not a question
of priors and is checked separately by coachmodel.range_check.

Usage:
    python -m coachmodel.bayes_check
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from coachmodel.baseline import TASKS
from coachmodel.build_db import DATABASE_PATH, REPO_ROOT
from coachmodel.coach_effects import (
    CHOSEN_TAUS, LEVEL_COLUMNS, GroupEffects, coach_standard_errors, fit_on_all_games,
)
from coachmodel.scout_report import MIN_GAMES

SWEEPS = 4000
WARM_UP = 1000
CHAINS = 2
TOLERANCE = 0.10  # the pass line: posterior sd within 10% of the Laplace joint error
HALF_NORMAL_SCALE = 1.0  # prior on each tau, wide for log-odds effects
RESULTS_PATH = REPO_ROOT / "reports" / "bayes_check_timeout.csv"  # one file per task, named like this
DEFAULT_GAMES_FRACTION = {"timeout": 1.0, "substitution": 0.3}
SAMPLE_SEED = 0


@dataclass
class Problem:
    offset: np.ndarray
    labels: np.ndarray
    coach_of_row: np.ndarray
    stint_of_row: np.ndarray
    coach_of_stint: np.ndarray
    coaches: int
    stints: int
    player_of_row: np.ndarray | None = None  # substitutions only
    players: int = 0


def row_log_likelihood(log_odds, labels):
    return labels * log_odds - np.logaddexp(0, log_odds)


def conditional_sd(problem: Problem, log_odds, index, count, tau):
    """1 / sqrt(curvature) for each effect with the others held fixed: the proposal scale."""
    p = 1 / (1 + np.exp(-log_odds))
    return 1 / np.sqrt(np.bincount(index, p * (1 - p), minlength=count) + 1 / tau ** 2)


def metropolis_block(problem, log_odds, effects, index, count, tau, scale, rng):
    """Propose a new value for every effect in the block at once; each is accepted or not
    on its own rows, since the rows of different effects do not overlap."""
    proposal = effects + scale * rng.standard_normal(count)
    shift = (proposal - effects)[index]
    gain = np.bincount(index, row_log_likelihood(log_odds + shift, problem.labels)
                       - row_log_likelihood(log_odds, problem.labels), minlength=count)
    gain += (effects ** 2 - proposal ** 2) / (2 * tau ** 2)
    accept = np.log(rng.random(count)) < gain
    effects = np.where(accept, proposal, effects)
    return effects, log_odds + np.where(accept[index], shift, 0.0), accept.mean()


def ridge_move(coach, stint, problem, tau_coach, tau_stint, rng):
    """Exact draw of d in (coach + d, stints - d): the likelihood is unchanged, so d's
    distribution is the product of the normal priors."""
    stints_per_coach = np.bincount(problem.coach_of_stint, minlength=problem.coaches)
    stint_sum = np.bincount(problem.coach_of_stint, stint, minlength=problem.coaches)
    precision = 1 / tau_coach ** 2 + stints_per_coach / tau_stint ** 2
    mean = (-coach / tau_coach ** 2 + stint_sum / tau_stint ** 2) / precision
    d = mean + rng.standard_normal(problem.coaches) / np.sqrt(precision)
    return coach + d, stint - d[problem.coach_of_stint]


def tau_step(tau, effects, rng, step=0.1):
    """Random walk on log tau; the log-posterior includes the half-normal prior and the
    Jacobian of the log."""
    def log_posterior(value):
        return (-len(effects) * np.log(value) - np.sum(effects ** 2) / (2 * value ** 2)
                - value ** 2 / (2 * HALF_NORMAL_SCALE ** 2) + np.log(value))
    proposal = tau * np.exp(step * rng.standard_normal())
    return proposal if np.log(rng.random()) < log_posterior(proposal) - log_posterior(tau) else tau


def sample(problem: Problem, start_coach, start_stint, taus, rng, sweeps=SWEEPS, warm_up=WARM_UP,
           start_player=None) -> dict:
    """One chain. taus is (coach, stint) or, with players, (coach, stint, player). Returns
    kept draws of the coach and stint effects and the taus, and acceptance. Players, when
    present, are a third block: each row has one player, so they too update all at once."""
    coach, stint = start_coach.copy(), start_stint.copy()
    with_players = problem.players > 0
    player = start_player.copy() if with_players else None
    tau_coach, tau_stint, tau_player = (*taus, None) if len(taus) == 2 else taus
    log_odds = problem.offset + coach[problem.coach_of_row] + stint[problem.stint_of_row]
    if with_players:
        log_odds = log_odds + player[problem.player_of_row]
        player_scale = 2.0 * conditional_sd(problem, log_odds, problem.player_of_row, problem.players, tau_player)
    coach_scale = 2.0 * conditional_sd(problem, log_odds, problem.coach_of_row, problem.coaches, tau_coach)
    stint_scale = 2.0 * conditional_sd(problem, log_odds, problem.stint_of_row, problem.stints, tau_stint)
    coach_draws, stint_draws, player_draws, tau_draws, acceptance = [], [], [], [], []
    for sweep in range(sweeps):
        coach, log_odds, accepted_coach = metropolis_block(problem, log_odds, coach, problem.coach_of_row,
                                                           problem.coaches, tau_coach, coach_scale, rng)
        stint, log_odds, accepted_stint = metropolis_block(problem, log_odds, stint, problem.stint_of_row,
                                                           problem.stints, tau_stint, stint_scale, rng)
        coach, stint = ridge_move(coach, stint, problem, tau_coach, tau_stint, rng)
        tau_coach, tau_stint = tau_step(tau_coach, coach, rng), tau_step(tau_stint, stint, rng)
        if with_players:
            player, log_odds, _ = metropolis_block(problem, log_odds, player, problem.player_of_row,
                                                   problem.players, tau_player, player_scale, rng)
            tau_player = tau_step(tau_player, player, rng)
        if sweep >= warm_up:
            coach_draws.append(coach.copy())
            stint_draws.append(stint.copy())
            if with_players:
                player_draws.append(player.copy())
            tau_draws.append((tau_coach, tau_stint, tau_player) if with_players else (tau_coach, tau_stint))
            acceptance.append((accepted_coach, accepted_stint))
    return {"coach": np.array(coach_draws), "stint": np.array(stint_draws), "player": np.array(player_draws),
            "tau": np.array(tau_draws),
            "acceptance": np.mean(acceptance, axis=0)}


def split_r_hat(chains: np.ndarray) -> np.ndarray:
    """Gelman-Rubin statistic per parameter from draws shaped (chain, draw, parameter);
    near 1 when the chains agree."""
    halves = np.concatenate(np.split(chains[:, : chains.shape[1] // 2 * 2], 2, axis=1))
    n = halves.shape[1]
    within = halves.var(axis=1, ddof=1).mean(axis=0)
    between = n * halves.mean(axis=1).var(axis=0, ddof=1)
    return np.sqrt(((n - 1) / n * within + between / n) / within)


def problem_from_rows(rows: pd.DataFrame, offset, labels, with_players: bool = False):
    """The sampler's inputs, and the coach, stint (and player) names in index order."""
    coach_codes, coach_names = pd.factorize(rows["coach_name"], sort=True)
    stint_codes, stint_names = pd.factorize(rows["stint"], sort=True)
    coach_of_stint = pd.Series(coach_codes).groupby(stint_codes).first().to_numpy()
    problem = Problem(np.asarray(offset, float), np.asarray(labels, float), coach_codes, stint_codes,
                      coach_of_stint, len(coach_names), len(stint_names))
    names = [list(coach_names), list(stint_names)]
    if with_players:
        player_codes, player_names = pd.factorize(rows["person_id"], sort=True)
        problem.player_of_row, problem.players = player_codes, len(player_names)
        names.append(list(player_names))
    return problem, *names


def games_sample(rows: pd.DataFrame, fraction: float, rng) -> np.ndarray:
    """Row mask keeping a random fraction of games (all their rows)."""
    games = rows["game_id"].unique()
    kept = rng.choice(games, int(round(fraction * len(games))), replace=False)
    return rows["game_id"].isin(kept).to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", choices=sorted(DEFAULT_GAMES_FRACTION), default="timeout")
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    parser.add_argument("--sweeps", type=int, default=SWEEPS)
    parser.add_argument("--games-fraction", type=float, default=None,
                        help="sample this share of games (default: all for timeouts, 30%% for substitutions)")
    args = parser.parse_args()
    task_name, task = args.task, TASKS[args.task]
    fraction = args.games_fraction or DEFAULT_GAMES_FRACTION[task_name]
    taus = CHOSEN_TAUS[task_name]
    with_players = "player" in taus

    with duckdb.connect(str(args.database), read_only=True) as connection:
        model, rows, offset = fit_on_all_games(connection, task_name)
    if fraction < 1:
        # A sample of games keeps the chains to minutes; the Laplace answer it is checked
        # against is refit on the same games, so the comparison stays like for like.
        keep = games_sample(rows, fraction, np.random.default_rng(SAMPLE_SEED))
        rows, offset = rows[keep].reset_index(drop=True), offset[keep]
        model = GroupEffects(rows, {level: LEVEL_COLUMNS[level] for level in taus}).fit(
            offset, rows[task.label].to_numpy(), rows, taus)
    labels = rows[task.label].to_numpy()
    laplace = coach_standard_errors(model, rows, offset, labels, taus, "joint")
    page = coach_standard_errors(model, rows, offset, labels, taus, "clustered")  # the page's "Usual habit"
    problem, coach_names, stint_names, *player_names = problem_from_rows(rows, offset, labels, with_players)
    start_coach = np.array([model.effects["coach"][name] for name in coach_names])
    start_stint = np.array([model.effects["stint"][name] for name in stint_names])
    start_player = np.array([model.effects["player"][name] for name in player_names[0]]) if with_players else None
    tau_start = tuple(taus[level] for level in ["coach", "stint", "player"] if level in taus)

    chains = [sample(problem, start_coach, start_stint, tau_start, np.random.default_rng(chain),
                     sweeps=args.sweeps, warm_up=args.sweeps // 4, start_player=start_player)
              for chain in range(CHAINS)]
    coach_draws = np.stack([chain["coach"] for chain in chains])
    tau_draws = np.stack([chain["tau"] for chain in chains])
    r_hat = split_r_hat(np.concatenate([coach_draws, tau_draws], axis=2))

    games = rows.groupby("coach_name")["game_id"].nunique()
    table = pd.DataFrame({
        "games": games.reindex(coach_names).to_numpy(),
        "mode": start_coach, "posterior mean": coach_draws.mean(axis=(0, 1)),
        "laplace sd": laplace.reindex(coach_names).to_numpy(), "posterior sd": coach_draws.std(axis=(0, 1)),
        "page sd": page.reindex(coach_names).to_numpy(),
    }, index=coach_names)
    table["sd ratio"] = table["posterior sd"] / table["laplace sd"]
    table["vs page"] = table["posterior sd"] / table["page sd"]
    # "A real habit" on the page: his Usual habit range excludes average. The Bayesian
    # version keeps the page's game-clustering factor (page sd / joint sd), which is not a
    # question of priors, and swaps in the posterior's mean and spread.
    table["page says real"] = table["mode"].abs() > 1.96 * table["page sd"]
    bayes_sd = table["posterior sd"] * table["page sd"] / table["laplace sd"]
    table["bayes says real"] = table["posterior mean"].abs() > 1.96 * bayes_sd
    # The page shows coaches with MIN_GAMES+ games in all the data; a sample of games
    # scales that down.
    shown = table[table["games"] >= MIN_GAMES * fraction]

    levels = "coach, coach-team stint and player" if with_players else "coach and coach-team stint"
    print(f"{task_name} model: {len(rows):,} decisions in {rows['game_id'].nunique():,} games "
          f"({fraction:.0%} of games), {levels} effects; {CHAINS} chains x {args.sweeps} sweeps "
          "(first quarter dropped)")
    print(f"acceptance (coach, stint): {np.mean([c['acceptance'] for c in chains], axis=0).round(2)}; "
          f"largest R-hat {r_hat.max():.3f} (near 1 = the chains agree)\n")
    for column, name in enumerate([level for level in ["coach", "stint", "player"] if level in taus]):
        low, high = np.percentile(tau_draws[:, :, column], [2.5, 97.5])
        print(f"tau_{name:6s} posterior {tau_draws[:, :, column].mean():.3f} ({low:.3f} to {high:.3f}); "
              f"the page uses {taus[name]}")
    within = (shown["sd ratio"] - 1).abs() <= TOLERANCE
    print(f"\ncoaches on the page ({len(shown)}): posterior sd / Laplace joint sd "
          f"median {shown['sd ratio'].median():.2f}, range {shown['sd ratio'].min():.2f} to {shown['sd ratio'].max():.2f}")
    print(f"posterior sd / the page's game-clustered sd: median {shown['vs page'].median():.2f}, "
          f"range {shown['vs page'].min():.2f} to {shown['vs page'].max():.2f} (above 1: the page's range is too narrow)")
    print(f"posterior mean minus the page's effect: largest {(shown['posterior mean'] - shown['mode']).abs().max():.3f} "
          f"log-odds (median Laplace sd {shown['laplace sd'].median():.3f})")
    print(f"pass line (every one within {TOLERANCE:.0%}): {'PASS' if within.all() else 'FAIL'} "
          f"({within.sum()} of {len(shown)})")
    flips = shown[shown["page says real"] != shown["bayes says real"]]
    print(f"'A real habit': page {int(shown['page says real'].sum())}, full Bayes "
          f"{int(shown['bayes says real'].sum())}; calls that change: "
          f"{', '.join(flips.index) if len(flips) else 'none'}")
    results_path = RESULTS_PATH.with_name(f"bayes_check_{task_name}.csv")
    table.to_csv(results_path, index_label="coach")
    print(f"per-coach table saved to {results_path.relative_to(REPO_ROOT)}")
    print("\nfurthest from 1:")
    print(shown.reindex((shown["sd ratio"] - 1).abs().sort_values(ascending=False).index).head(8).round(3).to_string())


if __name__ == "__main__":
    main()
