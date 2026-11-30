"""Are lineups worth more at the end of close games?

The foul-trouble audit gives each coach one number for his starters' value over his
bench (RAPM, points per 48 minutes) and uses it at every minute of the game. If a
starter's edge is bigger in the last 6 minutes of a close game (within 5 points, the
page's "close game"), the audit undervalues saving him for that stretch, and coaches who
bench starters in foul trouble look worse than they are.

Test, cross-fitted by game so no segment is scored by values fit on itself:
  1. Fit RAPM on the training games' segments, leaving out every close-late segment.
  2. For each held-out segment, its lineup edge = sum(home values) - sum(away values).
  3. Regress the held-out margin per 48 on the lineup edge, separately by moment.
Then, since that ratio's range is wide, the per-coach foul-trouble audit is rerun with a
starter's edge in the last 6 minutes scaled to each end of it, to see whether any
verdict depends on the constant-edge assumption.

A slope of 1 would mean values transfer fully; ridge shrinkage and noise pull every slope
the same way, so the question is the ratio of the close-late slope to the slope in other
segments: above 1 means lineups matter more at the end of close games. Ranges resample
games (the RAPM values are held fixed, so they understate uncertainty a little).

Usage:
    python -m coachmodel.close_late_value
"""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from coachmodel.build_db import DATABASE_PATH
from coachmodel.player_value import FOLDS, SEGMENTS_SQL, choose_alpha, design, players_in
from coachmodel.scout_report import CLOSE_GAME_MAX_MARGIN, CLOSE_GAME_MAX_SECONDS_LEFT

BOOTSTRAPS = 2000
AUDIT_SEED = 124  # the audit's own seed, so the 1.0 column matches the page
REGULATION_SECONDS = 48 * 60

MOMENTS_SQL = """
    -- Label each lineup segment by when it starts: the last 6 minutes of the 4th, and
    -- whether the game is close (within 5 points) at that moment.
    WITH segments AS ({segments})
    SELECT *,
        CASE
            WHEN seg_from >= {late_from} AND seg_from < {regulation} AND abs(home_margin_at_start) <= {margin}
                THEN 'close, last 6 minutes'
            WHEN seg_from >= {late_from} AND seg_from < {regulation} THEN 'not close, last 6 minutes'
            WHEN seg_from < {late_from} AND abs(home_margin_at_start) <= {margin} THEN 'close, earlier'
            WHEN seg_from < {late_from} THEN 'not close, earlier'
            ELSE 'overtime'
        END AS moment
    FROM segments
"""


def moments_sql() -> str:
    return MOMENTS_SQL.format(segments=SEGMENTS_SQL.read_text(), late_from=REGULATION_SECONDS - CLOSE_GAME_MAX_SECONDS_LEFT,
                              regulation=REGULATION_SECONDS, margin=CLOSE_GAME_MAX_MARGIN)


def held_out_lineup_edge(segments: pd.DataFrame, fit_on: np.ndarray, alpha: float,
                         folds: int = FOLDS) -> np.ndarray:
    """Each segment's lineup edge (home minus away, points per 48) from RAPM values fit on
    other games' segments where fit_on is True."""
    matrix, margin, weights = design(segments, players_in(segments))
    edge = np.empty(len(segments))
    for train, test in GroupKFold(folds).split(matrix, margin, segments["game_id"].to_numpy()):
        train = train[fit_on[train]]
        model = Ridge(alpha=alpha).fit(matrix[train], margin[train], sample_weight=weights[train])
        edge[test] = matrix[test] @ model.coef_
    return edge


def weighted_slope(edge, margin, weights) -> float:
    """Weighted least-squares slope of margin on edge, with an intercept."""
    edge_mean, margin_mean = np.average(edge, weights=weights), np.average(margin, weights=weights)
    return float(np.sum(weights * (edge - edge_mean) * (margin - margin_mean))
                 / np.sum(weights * (edge - edge_mean) ** 2))


def slopes_by_moment(table: pd.DataFrame) -> pd.Series:
    return table.groupby("moment").apply(
        lambda group: weighted_slope(group["edge"].to_numpy(), group["margin"].to_numpy(), group["weight"].to_numpy()))


def bootstrap_slopes(table: pd.DataFrame, rng, draws: int = BOOTSTRAPS) -> pd.DataFrame:
    """Slopes by moment for whole-game resamples. Sums per game make each draw fast."""
    table = table.assign(we=table["weight"] * table["edge"], wm=table["weight"] * table["margin"],
                         wee=table["weight"] * table["edge"] ** 2, wem=table["weight"] * table["edge"] * table["margin"])
    sums = table.groupby(["moment", "game_id"])[["weight", "we", "wm", "wee", "wem"]].sum()
    games = table["game_id"].unique()
    results = []
    for _ in range(draws):
        counts = pd.Series(rng.multinomial(len(games), np.full(len(games), 1 / len(games))), index=games)
        weighted = sums.mul(counts.reindex(sums.index.get_level_values("game_id")).to_numpy(), axis=0)
        total = weighted.groupby(level="moment").sum()
        covariance = total["wem"] - total["we"] * total["wm"] / total["weight"]
        variance = total["wee"] - total["we"] ** 2 / total["weight"]
        results.append(covariance / variance)
    return pd.DataFrame(results)


def audit_sensitivity(connection, late_multipliers) -> pd.DataFrame:
    """Each audited coach's foul-handling cost (win probability per starter-game) with a
    starter's late edge scaled by each multiplier. Point estimates only."""
    from coachmodel.foul_trouble_audit import audit_coaches
    return pd.DataFrame({
        multiplier: audit_coaches(connection, np.random.default_rng(AUDIT_SEED), bootstrap_samples=0,
                                  late_multiplier=multiplier)["cost per starter-game"]
        for multiplier in late_multipliers})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    args = parser.parse_args()

    with duckdb.connect(str(args.database), read_only=True) as connection:
        segments = connection.sql(moments_sql()).df()
        matrix, margin, weights = design(segments, players_in(segments))
        close_late = (segments["moment"] == "close, last 6 minutes").to_numpy()
        # RAPM strength chosen as player_value chooses it, on the segments the values are fit to.
        alpha, _ = choose_alpha(matrix[~close_late], margin[~close_late], weights[~close_late],
                                segments["game_id"].to_numpy()[~close_late])
        edge = held_out_lineup_edge(segments, fit_on=~close_late, alpha=alpha)
        table = pd.DataFrame({"game_id": segments["game_id"], "moment": segments["moment"],
                              "edge": edge, "margin": margin, "weight": weights})

        slopes = slopes_by_moment(table)
        draws = bootstrap_slopes(table, np.random.default_rng(0))
        minutes = segments.groupby("moment")["minutes"].sum()
        print(f"{len(segments):,} lineup segments in {segments['game_id'].nunique():,} games; RAPM alpha {alpha}, "
              f"fit without close-late segments, {FOLDS}-fold by game\n")
        print("how much the held-out lineup edge moves the margin (slope; 95% range over games):")
        for moment in ["close, last 6 minutes", "not close, last 6 minutes", "close, earlier",
                       "not close, earlier", "overtime"]:
            low, high = draws[moment].quantile([0.025, 0.975])
            print(f"  {moment:27s} {slopes[moment]:.2f} ({low:.2f} to {high:.2f})   {minutes[moment]:>9,.0f} minutes")
        print("\nratio to the slope in close games earlier on (above 1: lineups matter more at the end of close games):")
        ratio = draws["close, last 6 minutes"] / draws["close, earlier"]
        for moment in ["close, last 6 minutes", "not close, last 6 minutes"]:
            low, high = (draws[moment] / draws["close, earlier"]).quantile([0.025, 0.975])
            verdict = "no measurable difference" if low <= 1 <= high else ("more" if low > 1 else "less")
            print(f"  {moment:27s} {slopes[moment] / slopes['close, earlier']:.2f} ({low:.2f} to {high:.2f})  {verdict}")

        ends = [round(float(end), 2) for end in ratio.quantile([0.025, 0.975])]
        costs = audit_sensitivity(connection, [1.0, *ends]) * 100
    print(f"\nfoul-trouble audit with a starter's last-6-minute edge at {ends[0]}x and {ends[1]}x "
          "(win probability points per starter-game):")
    for end in ends:
        shift = costs[end] - costs[1.0]
        print(f"  {end}x: rank agreement {costs[end].rank().corr(costs[1.0].rank()):.3f}, "
              f"median change {shift.median():+.4f}, largest {shift.abs().max():.4f}")
    print(costs.round(3).to_string())


if __name__ == "__main__":
    main()
