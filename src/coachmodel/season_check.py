"""Do coaches' habits really change from season to season, or is a season-by-season graph noise?

The page graphs each coach's timeout habit season by season; this checks whether a graph of
substitutions would show anything real too, and re-checks timeouts the same way.

    statistic   coach-seasons (15+ games) that clearly depart from the coach's usual habit:
                the season's 95% range on the graph misses his usual habit (|z| > 1.96, z = the
                season's departure over its range's standard error, as the graph computes it)
    chance      if no coach ever changed, the fitted departure is the raw one shrunk by
                k = information / (information + 1 / drift sd^2), so z is normal with variance k
                and a season clears 1.96 with probability 2 * Phi(-1.96 / sqrt(k)); the sum over
                coach-seasons is the count expected by chance, with no refitting needed
    pass line   (written before the results) graph substitutions season by season only if more
                coach-seasons clearly depart than chance gives, one-sided p < 0.05 (exact,
                Poisson-binomial over the coach-seasons' own chance probabilities)
    honesty     every game goes to one of two halves (style_check's split) and each half is fit on
                its own; a coach-season's two raw departures should differ by what their
                information allows. The spread of that z (robust: 1.4826 x median absolute
                deviation) is how much wider the ranges must be (SEASON_RANGE_WIDENING)

Results (2026-12-06, before widening): timeouts 15 of 156 coach-seasons clear, 2.4 by chance
(p = 2e-8); substitutions 95 of 156, 6.7 by chance (p = 2e-87). Halves: timeouts z spread 0.79
(97% inside), honest; substitutions 1.18 (robust 1.27, 89% inside), so their ranges are widened
1.27x. Part of the substitution swings is the league's own trend (59,019 players taken out in
2025-26 against 51,860 the pooled model expects, +14%; 2021-22 -8%), which the pooled model,
having no season term, puts on every coach's season.

Usage:
    python -m coachmodel.season_check
"""

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

from coachmodel.baseline import build_model
from coachmodel.build_db import DATABASE_PATH
from coachmodel.coach_effects import (
    LEVEL_COLUMNS, SEASON_DRIFT_SD, GroupEffects, describing_task, fit_on_all_games, load_task_rows,
    pooled_log_odds, season_weighted_taus,
)
from coachmodel.scout_report import SEASON_RANGE_WIDENING, habit_seasons
from coachmodel.style_check import HALVES_SQL

CLEAR = norm.ppf(0.975)


def chance_of_clear(information: np.ndarray, drift_sd: float) -> np.ndarray:
    """Probability a season clears the line when the coach did not change at all."""
    shrink = information / (information + 1 / drift_sd**2)
    return 2 * norm.cdf(-CLEAR / np.sqrt(shrink))


def at_least(count: int, probabilities: np.ndarray) -> float:
    """P(at least count successes) for independent trials with these probabilities."""
    distribution = np.array([1.0])
    for probability in probabilities:
        distribution = np.convolve(distribution, [1 - probability, probability])
    return float(distribution[count:].sum())


def departure_summary(seasons: pd.DataFrame, drift_sd: float) -> dict:
    """seasons: one row per coach-season with its departure z and its information."""
    chance = chance_of_clear(seasons["information"].to_numpy(), drift_sd)
    clear = int((seasons["z"].abs() > CLEAR).sum())
    return {"coach_seasons": len(seasons), "clear": clear, "by_chance": float(chance.sum()),
            "p_value": at_least(clear, chance)}


def raw_departures(table: pd.DataFrame, task_name: str) -> pd.DataFrame:
    """Undo habit_seasons' shrinkage and widening: each season's unpenalized departure and its
    variance from the likelihood alone."""
    precision = table["information"] + 1 / SEASON_DRIFT_SD[task_name] ** 2
    fitted = table["z"] * SEASON_RANGE_WIDENING[task_name] / np.sqrt(precision)
    return pd.DataFrame({"raw": fitted * precision / table["information"], "variance": 1 / table["information"]})


def half_disagreement(first: pd.DataFrame, second: pd.DataFrame) -> pd.Series:
    """z of the difference between two halves' raw departures, per coach-season in both."""
    both = first.join(second, lsuffix="_a", rsuffix="_b", how="inner")
    return (both["raw_a"] - both["raw_b"]) / np.sqrt(both["variance_a"] + both["variance_b"])


def robust_spread(values: pd.Series) -> float:
    return float(1.4826 * (values - values.median()).abs().median())


def fit_halves(connection, task_name: str) -> pd.Series:
    halves = dict(connection.sql(HALVES_SQL).fetchall())
    task, taus = describing_task(task_name), season_weighted_taus(task_name)
    rows = load_task_rows(connection, task)
    pooled = build_model(task).fit(rows, rows[task.label])  # one league model for both halves
    rows["half"] = rows["game_id"].map(halves)
    raw = []
    for half in (0, 1):
        part = rows[rows["half"] == half].reset_index(drop=True)
        offset = pooled_log_odds(pooled, part)
        columns = {level: LEVEL_COLUMNS[level] for level in taus}
        model = GroupEffects(part, columns).fit(offset, part[task.label].to_numpy(), part, taus)
        raw.append(raw_departures(habit_seasons((model, part, offset), task_name), task_name))
    return half_disagreement(*raw)


def main() -> None:
    connection = duckdb.connect(str(DATABASE_PATH), read_only=True)
    for task_name in ("timeout", "substitution"):
        print(f"fitting the season-weighted {task_name} model on every game...", flush=True)
        table = habit_seasons(fit_on_all_games(connection, task_name, season_weighted_taus(task_name)), task_name)
        summary = departure_summary(table, SEASON_DRIFT_SD[task_name])
        print(f"{task_name}: {summary['clear']} of {summary['coach_seasons']} coach-seasons clearly depart from "
              f"the coach's usual habit; {summary['by_chance']:.1f} expected by chance (p = {summary['p_value']:.2g})")
        clearest = table.reindex(table["z"].abs().sort_values(ascending=False).index).head(8)
        print(clearest[["ratio", "low", "high", "z"]].round(2).to_string(), flush=True)
        z = fit_halves(connection, task_name)
        print(f"{task_name}, two halves of the games: {len(z)} coach-seasons; z spread {z.std():.2f} "
              f"(robust {robust_spread(z):.2f}, honest is 1); inside 95%: {(z.abs() < CLEAR).mean():.0%}", flush=True)
    print("\nPass line: graph substitutions only if their p < 0.05.")


if __name__ == "__main__":
    main()
