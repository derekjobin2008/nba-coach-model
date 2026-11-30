"""Does RAPM understate how much better starters are than their bench?

The foul-trouble audit values a starter by his RAPM minus his bench's. Ridge pulls every
player toward average, so the gap between a good starter and a weaker backup may come out
too small, and a too-small gap makes benching him look cheap.

Direct check, with no player values at all: within each game, compare stretches where a
team has more of that night's starters on the court with stretches where it has fewer.
    margin per 48 = game's own level + gap x (home starters on court - away starters) + noise
With a separate level for every game (the game's average, removed), the gap is points per
48 for each starter swapped in for a bench player, measured from the score alone. The
same regression on RAPM's held-out lineup edge (values fit on other games) gives the gap
RAPM implies. Their ratio above 1 means RAPM understates it. The foul-trouble audit is
then rerun with every coach's starter value scaled by that ratio and its upper end.

Only close stretches (within MAX_MARGIN points at the start) count, so blowout garbage
time, where benches play and nobody tries hard, does not drive the answer. Ranges
resample games.

Usage:
    python -m coachmodel.starter_gap_check
"""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from coachmodel.build_db import DATABASE_PATH
from coachmodel.close_late_value import held_out_lineup_edge
from coachmodel.player_value import SEGMENTS_SQL, choose_alpha, design, players_in

MAX_MARGIN = 10
BOOTSTRAPS = 2000

STARTERS_SQL = """
    -- Each lineup segment with how many of each team's starters that night are on the court.
    WITH segments AS ({segments}),
    starters AS (
        SELECT game_id, list(DISTINCT person_id) AS starter_ids
        FROM stints
        WHERE period = 1 AND start_action_id = 0
        GROUP BY game_id
    )
    SELECT s.*,
        len(list_intersect(s.home_players, st.starter_ids)) AS home_starters,
        len(list_intersect(s.away_players, st.starter_ids)) AS away_starters
    FROM segments AS s JOIN starters AS st USING (game_id)
"""


def within_game_slope(table: pd.DataFrame, outcome: str) -> float:
    """Weighted slope of outcome on the starter difference, each game's own level removed."""
    weighted = table.assign(wx=table["weight"] * table["starter_difference"], wy=table["weight"] * table[outcome])
    sums = weighted.groupby("game_id")[["weight", "wx", "wy"]].transform("sum")
    x = table["starter_difference"] - sums["wx"] / sums["weight"]
    y = table[outcome] - sums["wy"] / sums["weight"]
    return float(np.sum(table["weight"] * x * y) / np.sum(table["weight"] * x * x))


def game_sums(table: pd.DataFrame, outcomes) -> pd.DataFrame:
    """Per-game sums that make the within-game slope cheap to recompute for a resample:
    slope = sum over games of (Sxy - Sx Sy / S) / sum of (Sxx - Sx^2 / S)."""
    w, x = table["weight"], table["starter_difference"]
    columns = {"s": w, "sx": w * x, "sxx": w * x * x}
    for outcome in outcomes:
        columns[f"sy_{outcome}"] = w * table[outcome]
        columns[f"sxy_{outcome}"] = w * x * table[outcome]
    return pd.DataFrame(columns).groupby(table["game_id"]).sum()


def slope_from_sums(sums: pd.DataFrame, outcome: str, counts=None) -> float:
    counts = np.ones(len(sums)) if counts is None else counts
    covariance = sums[f"sxy_{outcome}"] - sums["sx"] * sums[f"sy_{outcome}"] / sums["s"]
    variance = sums["sxx"] - sums["sx"] ** 2 / sums["s"]
    return float(np.sum(counts * covariance) / np.sum(counts * variance))


def audit_with_scaled_values(connection, scales) -> pd.DataFrame:
    """Each audited coach's foul-handling cost with starter values scaled. Point estimates."""
    from coachmodel.foul_trouble_audit import audit_coaches
    from coachmodel.close_late_value import AUDIT_SEED
    return pd.DataFrame({scale: audit_coaches(connection, np.random.default_rng(AUDIT_SEED), bootstrap_samples=0,
                                              value_scale=scale)["cost per starter-game"] for scale in scales})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    args = parser.parse_args()

    with duckdb.connect(str(args.database), read_only=True) as connection:
        segments = connection.sql(STARTERS_SQL.format(segments=SEGMENTS_SQL.read_text())).df()
        matrix, margin, weights = design(segments, players_in(segments))
        alpha, _ = choose_alpha(matrix, margin, weights, segments["game_id"].to_numpy())
        edge = held_out_lineup_edge(segments, fit_on=np.ones(len(segments), dtype=bool), alpha=alpha)
        table = pd.DataFrame({
            "game_id": segments["game_id"], "weight": weights, "margin": margin, "rapm": edge,
            "starter_difference": segments["home_starters"] - segments["away_starters"],
            "close": segments["home_margin_at_start"].abs() <= MAX_MARGIN,
        })
        close = table[table["close"]]
        sums = game_sums(close, ["margin", "rapm"])
        measured, implied = slope_from_sums(sums, "margin"), slope_from_sums(sums, "rapm")

        rng = np.random.default_rng(0)
        draws = []
        for _ in range(BOOTSTRAPS):
            counts = rng.multinomial(len(sums), np.full(len(sums), 1 / len(sums)))
            draws.append((slope_from_sums(sums, "margin", counts), slope_from_sums(sums, "rapm", counts)))
        draws = np.array(draws)
        ratio = draws[:, 0] / draws[:, 1]

        print(f"{len(close):,} close lineup segments (within {MAX_MARGIN} points) in "
              f"{close['game_id'].nunique():,} games; RAPM alpha {alpha}, values fit on other games\n")
        print("points per 48 for each starter swapped in for a bench player (95% range over games):")
        low, high = np.percentile(draws[:, 0], [2.5, 97.5])
        print(f"  measured from the score   {measured:5.2f} ({low:.2f} to {high:.2f})")
        low, high = np.percentile(draws[:, 1], [2.5, 97.5])
        print(f"  implied by RAPM           {implied:5.2f} ({low:.2f} to {high:.2f})")
        low, high = np.percentile(ratio, [2.5, 97.5])
        verdict = ("no measurable difference" if low <= 1 <= high
                   else ("RAPM understates it" if low > 1 else "RAPM overstates it"))
        print(f"  ratio                     {measured / implied:5.2f} ({low:.2f} to {high:.2f})  {verdict}")

        scales = [1.0, round(measured / implied, 2), round(float(high), 2)]
        costs = audit_with_scaled_values(connection, scales) * 100
    print("\nfoul-trouble audit with every starter value scaled (win probability points per starter-game):")
    for scale in scales[1:]:
        change = costs[scale] / costs[1.0].where(costs[1.0] != 0)
        print(f"  {scale}x: rank agreement {costs[scale].rank().corr(costs[1.0].rank()):.3f}, "
              f"costs {change.median():.2f}x as large (median)")
    print(costs.round(3).sort_values(1.0).to_string())


if __name__ == "__main__":
    main()
