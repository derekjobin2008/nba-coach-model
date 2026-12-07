"""Do coaches who call more timeouts also substitute more? A split-half check of the league map.

On the league map, timeout-heavy coaches look substitution-heavy too (correlation 0.46 over 49
coaches). Both numbers come from the same games, so anything those games share (an odd run of
situations the model does not see) could push both one way and make an unrelated pair look
linked. Here every game goes to one of two halves; each coach's timeout habit is fit on one
half and his substitution habit on the other, so the two numbers share no games.

    statistic   cross-half correlation: the average of corr(timeouts on half A, substitutions
                on half B) and corr(timeouts on B, substitutions on A), over coaches with at
                least MIN_GAMES games, on each coach's effect (log-odds)
    null        the habits are unrelated: shuffling which coach each substitution habit
                belongs to (the same shuffle for both halves) gives the null distribution
    pass line   (written before the results) the habits are linked if the permutation p is
                under 0.05; only then may the page say timeout-heavy coaches substitute more
    size        each habit's agreement with itself across halves (its split-half
                reliability) caps what a half-data correlation can show; dividing by
                sqrt(reliability of each) estimates the correlation between the coaches'
                true habits (the classic correction for attenuation)

Result (2026-12-06): 46 coaches; r = 0.42 on the same games and 0.42 across halves (permutation
p = 0.001); split-half reliability 0.96 (timeouts) and 0.98 (substitutions); true-habit correlation
0.43 (95% bootstrap range 0.17 to 0.64). Linked. Limit: a random split by game keeps each coach's
rosters and seasons in both halves, so this rules out shared noise, not circumstances his teams
share (a roster that needs more managing could raise both).

Usage:
    python -m coachmodel.style_check
"""

import duckdb
import numpy as np
import pandas as pd

from coachmodel.baseline import TASKS, build_model
from coachmodel.build_db import DATABASE_PATH
from coachmodel.coach_effects import CHOSEN_TAUS, LEVEL_COLUMNS, GroupEffects, load_task_rows, pooled_log_odds

MIN_GAMES = 82  # a season's worth, so a coach's habit is measured in both halves
PERMUTATIONS = 20000
BOOTSTRAPS = 5000

# Each game goes to one of two halves by a hash of its id: fixed from run to run, and unrelated
# to the coach, the team or the date.
HALVES_SQL = "SELECT game_id, hash(game_id) % 2 AS half FROM games"


def fit_coach_effects(rows: pd.DataFrame, task_name: str) -> pd.Series:
    """Each coach's effect (log-odds) from the pooled model plus partially pooled effects, all
    fit on these rows only, at the page's spreads."""
    task = TASKS[task_name]
    taus = CHOSEN_TAUS[task_name]
    pooled = build_model(task).fit(rows, rows[task.label])
    offset = pooled_log_odds(pooled, rows)
    columns = {level: LEVEL_COLUMNS[level] for level in taus}
    model = GroupEffects(rows, columns).fit(offset, rows[task.label].to_numpy(), rows, taus)
    return pd.Series(model.effects["coach"])


def correlation(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.corrcoef(first, second)[0, 1])


def style_summary(timeouts: tuple[np.ndarray, np.ndarray], substitutions: tuple[np.ndarray, np.ndarray],
                  rng: np.random.Generator) -> dict[str, float]:
    """timeouts and substitutions: each coach's effect on half A and on half B (same coach order)."""
    (timeout_a, timeout_b), (substitution_a, substitution_b) = timeouts, substitutions

    def cross(order):
        return (correlation(timeout_a, substitution_b[order]) + correlation(timeout_b, substitution_a[order])) / 2

    coaches = len(timeout_a)
    observed = cross(np.arange(coaches))
    shuffled = np.array([cross(rng.permutation(coaches)) for _ in range(PERMUTATIONS)])
    timeout_reliability = correlation(timeout_a, timeout_b)
    substitution_reliability = correlation(substitution_a, substitution_b)

    def corrected(rows):
        reliability = correlation(timeout_a[rows], timeout_b[rows]) * correlation(substitution_a[rows], substitution_b[rows])
        cross_rows = (correlation(timeout_a[rows], substitution_b[rows]) + correlation(timeout_b[rows], substitution_a[rows])) / 2
        return cross_rows / np.sqrt(reliability) if reliability > 0 else np.nan

    resampled = [corrected(rng.integers(0, coaches, coaches)) for _ in range(BOOTSTRAPS)]
    return {
        "coaches": coaches,
        "same_half": (correlation(timeout_a, substitution_a) + correlation(timeout_b, substitution_b)) / 2,
        "cross_half": observed,
        "p_value": float((np.sum(shuffled >= observed) + 1) / (PERMUTATIONS + 1)),
        "timeout_reliability": timeout_reliability,
        "substitution_reliability": substitution_reliability,
        "true_habits": corrected(np.arange(coaches)),
        "true_habits_low": float(np.nanpercentile(resampled, 2.5)),
        "true_habits_high": float(np.nanpercentile(resampled, 97.5)),
    }


def main() -> None:
    connection = duckdb.connect(str(DATABASE_PATH), read_only=True)
    halves = dict(connection.sql(HALVES_SQL).fetchall())
    effects, games = {}, None
    for task_name in ("timeout", "substitution"):
        rows = load_task_rows(connection, TASKS[task_name])
        rows["half"] = rows["game_id"].map(halves)
        if games is None:
            games = rows.groupby("coach_name")["game_id"].nunique()
        effects[task_name] = []
        for half in (0, 1):
            part = rows[rows["half"] == half].reset_index(drop=True)
            print(f"{task_name}, half {half}: {part['game_id'].nunique():,} games, {len(part):,} rows", flush=True)
            effects[task_name].append(fit_coach_effects(part, task_name))
    coaches = sorted(name for name in games.index[games >= MIN_GAMES]
                     if all(name in fit for task in effects.values() for fit in task))
    pick = lambda task: tuple(fit.reindex(coaches).to_numpy() for fit in effects[task])
    summary = style_summary(pick("timeout"), pick("substitution"), np.random.default_rng(124))
    print(f"\nCoaches with {MIN_GAMES}+ games: {summary['coaches']}")
    print(f"Same games (both habits from one half): r = {summary['same_half']:.2f}")
    print(f"Different games (each habit from the other half): r = {summary['cross_half']:.2f}, "
          f"permutation p = {summary['p_value']:.4f}")
    print(f"Split-half reliability: timeouts {summary['timeout_reliability']:.2f}, "
          f"substitutions {summary['substitution_reliability']:.2f}")
    print(f"Estimated correlation of true habits: {summary['true_habits']:.2f} "
          f"(95% bootstrap range {summary['true_habits_low']:.2f} to {summary['true_habits_high']:.2f})")
    print("Verdict:", "linked (p < 0.05)" if summary["p_value"] < 0.05 else "no measurable link")


if __name__ == "__main__":
    main()
