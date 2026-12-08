"""Scout report: a one-page website where you pick an NBA head coach and see how he
manages timeouts, substitutions, and foul trouble compared with an average coach.

Two steps, so the page can be restyled without refitting the models:
    compute  fit the models on every game and run the foul-trouble audit (about 15
             minutes); results are cached in data/scout_data.json
    render   write docs/index.html from the cached results (instant)

The page is a single self-contained file (data embedded), so it works from GitHub Pages
or opened straight from disk.

Usage:
    python -m coachmodel.scout_report            # compute, then render
    python -m coachmodel.scout_report --render   # render from the cache only
"""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.special import expit

from coachmodel.baseline import TASKS
from coachmodel.build_db import DATABASE_PATH, REPO_ROOT
from coachmodel.coach_effects import (
    CHOSEN_TAUS, SEASON_DRIFT_SD, coach_rate_ratios, fit_on_all_games, pooled_log_odds, season_weighted_taus,
)
from coachmodel import game_prediction, missing_players
from coachmodel.foul_trouble_audit import audit_coaches, league_foul_trouble_shares
from coachmodel.spread_averaging import averaged_coach_effects

CACHE_PATH = REPO_ROOT / "data" / "scout_data.json"
TEMPLATE_PATH = Path(__file__).with_name("scout_template.html")
PAGE_PATH = REPO_ROOT / "docs" / "index.html"
HEAD_COACHES_PATH = REPO_ROOT / "data" / "head_coaches.csv"
MIN_GAMES = 40  # coaches with fewer regular-season games are left off the page
# A close game, for the "most likely next moves" card: within this many points with at
# most this many seconds left in the 4th quarter.
CLOSE_GAME_MAX_MARGIN = 5
CLOSE_GAME_MAX_SECONDS_LEFT = 360
# About 15 games: a season with fewer is too unsure to graph. A substitution row is one player
# on the floor at a stoppage, so the same games give five times the rows.
MIN_SEASON_ROWS = {"timeout": 2000, "substitution": 10000}
# How much wider a season's range must be than its likelihood says, measured by fitting two
# halves of the games (season_check, 2026-12-06): the halves of a coach-season disagreed
# 1.27 times as much as substitution ranges allowed (the players at one stoppage are not
# independent), and 0.79 times for timeouts, which are left as they are.
SEASON_RANGE_WIDENING = {"timeout": 1.0, "substitution": 1.27}
MIN_PLAYER_STOPPAGES = 30  # a player needs this many close-game stoppages on the floor to be ranked
TOP_MOVES = 3
# The moves card's what-if controls: his team's margin and the time left in the 4th.
SITUATION_MARGINS = [-8, -5, -3, -1, 0, 1, 3, 5, 8]
SITUATION_SECONDS = [360, 240, 120, 60, 30]
MAX_TIMEOUTS_LAST_THREE_MINUTES = 2  # NBA rule: at most 2 usable timeouts after 2:59 of the 4th

PLAYERS_PATH = REPO_ROOT / "data" / "raw" / "players.json"
PLAYER_NAMES_SQL = """
    SELECT PERSON_ID AS person_id, DISPLAY_FIRST_LAST AS player_name
    FROM read_json(?)
"""

COACH_GAMES_SQL = """
    -- Regular-season games per coach and team, with the seasons they span.
    SELECT c.coach_name, c.team, count(*) AS games,
           min(g.season) AS first_season, max(g.season) AS last_season
    FROM game_coaches AS c
    JOIN games AS g USING (game_id)
    JOIN (SELECT DISTINCT game_id FROM pbp) USING (game_id)
    WHERE g.season_type = 'Regular Season' AND c.coach_name IS NOT NULL
    GROUP BY ALL
"""


def stint_rate_ratios(model, rows: pd.DataFrame, offset: np.ndarray) -> pd.Series:
    """Per coach-team stint: predicted decisions with his coach and stint effects divided
    by what an average coach would make in the same situations."""
    total = offset + model.effects_for(rows)
    without = total - model.effects_for(rows, ["coach", "stint"])
    stints = rows["stint"].to_numpy()
    return pd.Series(expit(total)).groupby(stints).sum() / pd.Series(expit(without)).groupby(stints).sum()


def task_summary(connection, task_name: str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Per-coach rate ratios, per-stint rate ratios, and each coach's one-season
    uncertainty (log-odds)."""
    model, rows, offset = fit_on_all_games(connection, task_name)
    label = TASKS[task_name].label
    # Both ranges come from the coach effect averaged over how unsure the prior spreads are,
    # which matched a full Bayesian fit (coachmodel.spread_averaging, bayes_check): Usual
    # habit (and so "A real habit") from its uncertainty, One season from that plus the
    # year-to-year drift around the same center, so One season always contains Usual habit.
    # With the averaged error the drift's rolling-origin check still holds about 95%
    # (estimated from reports/range_check_pairs_*.csv: timeouts 96%, substitutions 94%).
    averaged = averaged_coach_effects(model, rows, offset, rows[label].to_numpy(), CHOSEN_TAUS[task_name])
    season = np.sqrt(averaged["sd"] ** 2 + SEASON_DRIFT_SD[task_name] ** 2)
    ratios = coach_rate_ratios(model, rows, offset, season, label, center_shift=averaged["shift"])
    tendency_ratios = coach_rate_ratios(model, rows, offset, averaged["sd"], label, center_shift=averaged["shift"])
    ratios["tendency_low"], ratios["tendency_high"] = tendency_ratios["low"], tendency_ratios["high"]
    return ratios, stint_rate_ratios(model, rows, offset), season


def latest_close_game(rows: pd.DataFrame) -> np.ndarray:
    """Stoppages in a close 4th quarter, from each coach's latest season."""
    close = (rows["is_fourth_or_overtime"].astype(bool) & ~rows["is_overtime"].astype(bool)
             & (rows["period_seconds_left"] <= CLOSE_GAME_MAX_SECONDS_LEFT)
             & (rows["abs_score_margin"] <= CLOSE_GAME_MAX_MARGIN))
    return (close & (rows["season"] == rows.groupby("coach_name")["season"].transform("max"))).to_numpy()


def with_situation(rows: pd.DataFrame, margin: int, seconds_left: int) -> pd.DataFrame:
    """The same stoppages with the score and the 4th-quarter clock set to one situation.
    Every feature that depends on them changes with them (the same definitions as
    sql/models/*_features.sql); everything else (fouls, minutes, who has the ball) stays as
    it was. A team cannot have more than 2 usable timeouts in the last 3 minutes."""
    changed = rows.copy()
    changed["score_margin"] = margin
    changed["abs_score_margin"] = abs(margin)
    changed["period_seconds_left"] = seconds_left
    changed["game_seconds_elapsed"] = 48 * 60 - seconds_left
    changed["is_last_two_minutes"] = seconds_left <= 120
    changed["is_late_and_close"] = seconds_left <= 180 and abs(margin) <= 6
    if seconds_left < 180 and "timeouts_remaining" in changed:
        changed["timeouts_remaining"] = changed["timeouts_remaining"].clip(upper=MAX_TIMEOUTS_LAST_THREE_MINUTES)
    return changed


def tenths_of_percent(probability) -> np.ndarray:
    """Whole tenths of a percent (12.3% -> 123): compact for the page, finer than shown."""
    return np.round(np.asarray(probability) * 1000).astype(int)


def move_probabilities(fitted, task_name: str, season_sd: pd.Series) -> pd.DataFrame:
    """Each coach's chance of each move at a close-game stoppage in his latest season,
    averaged over his real stoppages, from the season-weighted fit. Also what an average
    coach would do in the same stoppages (his coach, team, and season effects removed)
    and a 95% range from shifting those effects by his one-season uncertainty. fitted is
    fit_on_all_games with season_weighted_taus."""
    model, rows, offset = fitted
    chosen = latest_close_game(rows)
    close_rows = rows[chosen]
    coach_part = model.effects_for(close_rows, ["coach", "stint", "season"])
    spread = 1.96 * close_rows["coach_name"].map(season_sd).fillna(season_sd.max()).to_numpy()
    keys = pd.DataFrame({
        "coach_name": close_rows["coach_name"].to_numpy(),
        "season": close_rows["season"].to_numpy(),
        "move": "timeout" if task_name == "timeout" else close_rows["person_id"].to_numpy(),
    })

    def averaged(total):
        moves = keys.assign(probability=expit(total), league=expit(total - coach_part),
                            low=expit(total - spread), high=expit(total + spread))
        return moves.groupby(["coach_name", "season", "move"])[["probability", "league", "low", "high"]].mean()

    effects = model.effects_for(close_rows)
    summary = averaged(offset[chosen] + effects)
    summary["stoppages"] = keys.groupby(["coach_name", "season", "move"]).size()
    # What-if grid: the same stoppages with the score and clock the visitor picks, one
    # [probability, league, low, high] per situation, margins outer and times inner.
    cells = [averaged(pooled_log_odds(model.pooled, with_situation(close_rows, margin, seconds)) + effects)
             for margin in SITUATION_MARGINS for seconds in SITUATION_SECONDS]
    grid = np.stack([tenths_of_percent(cell.loc[summary.index].to_numpy()) for cell in cells], axis=1)
    summary["what_if"] = [cells_for_move.tolist() for cells_for_move in grid]
    if task_name == "substitution":
        summary = summary[summary["stoppages"] >= MIN_PLAYER_STOPPAGES]
    return summary.reset_index()


def habit_seasons(fitted, task_name: str) -> pd.DataFrame:
    """Per coach and season with enough stoppages, his habit that season: his predicted calls
    (timeouts, or players taken out) divided by what an average coach would make in the same
    stoppages, from the season-weighted fit (his usual habit plus that season's departure from
    it). The 95% range is that season's departure's only (from the curvature of its penalized
    likelihood at the fit, widened by SEASON_RANGE_WIDENING), so ranges compare his seasons with
    each other: how unsure his usual habit is would move every season together, and the tiles'
    Usual habit range already shows it. Also z, the departure over its standard error, and the information behind it (for
    season_check)."""
    model, rows, offset = fitted
    total = offset + model.effects_for(rows)
    average = total - model.effects_for(rows, ["coach", "stint", "season"])
    probability = expit(total)
    keys = [rows["coach_name"].to_numpy(), rows["season"].to_numpy()]
    information = pd.Series(probability * (1 - probability)).groupby(keys).sum()
    season_variance = 1 / (information + 1 / SEASON_DRIFT_SD[task_name] ** 2)
    standard_error = SEASON_RANGE_WIDENING[task_name] * np.sqrt(season_variance)
    spread = 1.96 * standard_error
    row_spread = spread.reindex(pd.MultiIndex.from_arrays(keys)).to_numpy()
    average_calls = pd.Series(expit(average)).groupby(keys).sum()

    def ratio(shift):
        return pd.Series(expit(total + shift)).groupby(keys).sum() / average_calls

    departure = pd.Series(model.effects_for(rows, ["season"])).groupby(keys).first()
    table = pd.DataFrame({"ratio": ratio(0.0), "low": ratio(-row_spread), "high": ratio(row_spread),
                          "z": departure / standard_error, "information": information,
                          "stoppages": pd.Series(probability).groupby(keys).size()})
    return table[table["stoppages"] >= MIN_SEASON_ROWS[task_name]]


def seasons_for_page(table: pd.DataFrame) -> dict[str, list[dict]]:
    return {coach_name: [{"season": season, "ratio": float(row.ratio), "low": float(row.low), "high": float(row.high)}
                         for (_, season), row in seasons.iterrows()]
            for coach_name, seasons in table.groupby(level=0)}


def at_least(count: int, probabilities: np.ndarray) -> float:
    """P(at least count successes) for independent trials with these probabilities (the
    Poisson-binomial tail, by convolving one trial at a time)."""
    distribution = np.array([1.0])
    for probability in probabilities:
        distribution = np.convolve(distribution, [1 - probability, probability])
    return float(distribution[max(count, 0):].sum())


def two_sided(count: int, probabilities: np.ndarray) -> float:
    """How surprising count is, high or low, if each trial has these probabilities."""
    return min(1.0, 2 * min(at_least(count, probabilities), 1 - at_least(count + 1, probabilities)))


# A night has up to 60 comparisons (30 coaches, two habits), so about 3 would pass a 1-in-20
# line by chance alone. Highlights control the false discovery rate instead (Benjamini-Hochberg):
# about 1 in 10 highlighted counts may be chance.
NIGHT_FALSE_DISCOVERY_RATE = 0.10


def benjamini_hochberg(p_values: list[float], rate: float) -> list[bool]:
    """Which p-values are discoveries at this false discovery rate: the largest k with the
    k-th smallest p at or under k/m * rate, and every p at or under that one."""
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    cutoff = -1.0
    for rank, index in enumerate(order, start=1):
        if p_values[index] <= rank / len(p_values) * rate:
            cutoff = p_values[index]
    return [p <= cutoff for p in p_values]


LAST_NIGHT_SQL = """
    -- The latest night of regular-season games with play-by-play: who played and the score.
    WITH played AS (
        SELECT DISTINCT game_id FROM pbp
    )
    SELECT game_id, game_date, home_team_id, away_team_id, home_team, away_team, home_points, away_points
    FROM games JOIN played USING (game_id)
    WHERE season_type = 'Regular Season'
      AND game_date = (SELECT max(game_date) FROM games JOIN played USING (game_id) WHERE season_type = 'Regular Season')
    ORDER BY game_id
"""


def night_counts(fitted, task_name: str, game_ids) -> pd.DataFrame:
    """Per game and team: moves he made at the stoppages the model compares, how many an
    average coach (this season's league level) would have made there, how many his own usual
    habit predicts, and how surprising his count is next to the average coach's (two-sided)."""
    model, rows, offset = fitted
    chosen = rows["game_id"].isin(game_ids).to_numpy()
    night = rows[chosen]
    average = expit(offset[chosen])
    usual = expit(offset[chosen] + model.effects_for(night))
    labels = night[TASKS[task_name].label].to_numpy().astype(int)
    result = []
    for (game_id, team_id, coach_name), positions in night.groupby(["game_id", "team_id", "coach_name"]).indices.items():
        made = int(labels[positions].sum())
        result.append({"game_id": game_id, "team_id": team_id, "coach_name": coach_name, "made": made,
                       "average": float(average[positions].sum()), "usual": float(usual[positions].sum()),
                       "p_value": two_sided(made, average[positions])})
    return pd.DataFrame(result)


def last_night(connection, fits: dict) -> dict | None:
    """The page's "Last night" section: each game on the latest night in the data, with both
    coaches' timeouts and substitutions next to an average coach's in the same situations."""
    games = connection.sql(LAST_NIGHT_SQL).df()
    if games.empty:
        return None
    counts = {task_name: night_counts(fitted, task_name, games["game_id"]).set_index(["game_id", "team_id"])
              for task_name, fitted in fits.items()}
    result = []
    for game in games.itertuples():
        sides = {}
        for side, team_id, team in (("home", game.home_team_id, game.home_team), ("away", game.away_team_id, game.away_team)):
            entry = {"team": team, "coach": None}
            for task_name, table in counts.items():
                if (game.game_id, team_id) in table.index:
                    row = table.loc[(game.game_id, team_id)]
                    entry["coach"] = row["coach_name"]
                    entry[task_name] = {key: (int(row[key]) if key == "made" else float(row[key]))
                                        for key in ("made", "average", "usual", "p_value")}
            sides[side] = entry
        result.append({"game_id": game.game_id, "home_points": int(game.home_points),
                       "away_points": int(game.away_points), **sides})
    entries = [side[task_name] for game in result for side in (game["home"], game["away"])
               for task_name in counts if task_name in side]
    for entry, clear in zip(entries, benjamini_hochberg([entry["p_value"] for entry in entries],
                                                        NIGHT_FALSE_DISCOVERY_RATE)):
        entry["clear"] = clear
    return {"date": games["game_date"].iloc[0].date().isoformat(), "games": result,
            "false_discovery_rate": NIGHT_FALSE_DISCOVERY_RATE}


def likely_moves(timeout_moves: pd.DataFrame, substitution_moves: pd.DataFrame, player_names: dict,
                 clearly_differs: dict) -> dict[str, dict]:
    """Per coach: his top moves at a close-game stoppage, ranked by probability."""
    timeout_moves = timeout_moves.assign(kind="timeout", label="Call a timeout")
    substitution_moves = substitution_moves.assign(
        kind="substitution", label="Take out " + substitution_moves["move"].map(player_names).fillna("a player"))
    every_move = pd.concat([timeout_moves, substitution_moves])
    result = {}
    for coach_name, moves in every_move.groupby("coach_name"):
        top = moves.sort_values("probability", ascending=False).head(TOP_MOVES)
        result[coach_name] = {
            "season": str(moves["season"].iloc[0]),
            "stoppages": int(timeout_moves.loc[timeout_moves["coach_name"] == coach_name, "stoppages"].sum()),
            "moves": [{
                "label": move.label, "kind": move.kind,
                "probability": float(move.probability), "low": float(move.low), "high": float(move.high),
                "league": float(move.league), "differs": bool(clearly_differs[move.kind].get(coach_name, False)),
                "what_if": move.what_if,
            } for move in top.itertuples()],
        }
    return result


def compute(connection: duckdb.DuckDBPyConnection, min_games: int = MIN_GAMES, players_path: Path = PLAYERS_PATH) -> dict:
    """Everything the page shows, for coaches with at least min_games regular-season games
    (player names for the likely-moves card from players_path)."""
    rng = np.random.default_rng(124)
    print("fitting the timeout model on every game...", flush=True)
    timeouts, timeout_stints, timeout_season_sd = task_summary(connection, "timeout")
    print("fitting the substitution model on every game (the slow one)...", flush=True)
    substitutions, substitution_stints, substitution_season_sd = task_summary(connection, "substitution")
    print("fitting the season-weighted models for the likely-moves card...", flush=True)
    clearly_differs = {kind: (table["tendency_low"] > 1) | (table["tendency_high"] < 1)
                       for kind, table in (("timeout", timeouts), ("substitution", substitutions))}
    player_names = dict(connection.execute(PLAYER_NAMES_SQL, [str(players_path)]).fetchall())
    timeout_fit = fit_on_all_games(connection, "timeout", season_weighted_taus("timeout"))
    substitution_fit = fit_on_all_games(connection, "substitution", season_weighted_taus("substitution"))
    moves = likely_moves(move_probabilities(timeout_fit, "timeout", timeout_season_sd),
                         move_probabilities(substitution_fit, "substitution", substitution_season_sd),
                         player_names, clearly_differs)
    seasons = {task_name: seasons_for_page(habit_seasons(fit, task_name))
               for task_name, fit in (("timeout", timeout_fit), ("substitution", substitution_fit))}
    night = last_night(connection, {"timeout": timeout_fit, "substitution": substitution_fit})
    print("rating teams for the who-would-win card...", flush=True)
    matchup = missing_players.card_data(connection, game_prediction.card_data(connection), player_names)
    print("running the foul-trouble audit...", flush=True)
    audit = audit_coaches(connection, rng)
    audit["cost rank"] = audit["cost per starter-game"].rank().astype(int)  # 1 = costs the most
    games = connection.sql(COACH_GAMES_SQL).df()
    data_range = connection.sql(
        "SELECT min(season), max(season), count(DISTINCT game_id), max(game_date) FROM games JOIN pbp USING (game_id) "
        "WHERE season_type = 'Regular Season'").fetchone()

    coaches = []
    for coach_name, stints in games.groupby("coach_name"):
        if stints["games"].sum() < min_games or coach_name not in timeouts.index:
            continue
        teams = []
        for _, stint in stints.sort_values("first_season").iterrows():
            key = f"{coach_name} ({stint['team']})"
            teams.append({
                "team": stint["team"], "games": int(stint["games"]),
                "seasons": stint["first_season"] if stint["first_season"] == stint["last_season"]
                else f"{stint['first_season']} to {stint['last_season']}",
                "timeout_ratio": float(timeout_stints.get(key, np.nan)),
                "substitution_ratio": float(substitution_stints.get(key, np.nan)),
            })
        coach = {
            "name": coach_name,
            "games": int(stints["games"].sum()),
            "teams": teams,
            "timeouts": {key: float(value) for key, value in timeouts.loc[coach_name].items()},
            "substitutions": {key: float(value) for key, value in substitutions.loc[coach_name].items()},
            "likely_moves": moves.get(coach_name),
            "timeout_seasons": seasons["timeout"].get(coach_name, []),
            "substitution_seasons": seasons["substitution"].get(coach_name, []),
            "foul_trouble": None,
        }
        if coach_name in audit.index:
            row = audit.loc[coach_name]
            coach["foul_trouble"] = {
                "close_games": int(row["close games"]),
                "q1_2_fouls": float(row["Q1 2 fouls"]), "q3_4_fouls": float(row["Q3 4 fouls"]),
                "q4_5_fouls": float(row["Q4 5 fouls"]),
                "cost_per_starter_game": float(row["cost per starter-game"]),
                "low": float(row["low"]), "high": float(row["high"]),
                "season_wins": float(row["season wins"]),
                "value_over_bench": float(row["value over bench"]),
                "cost_rank": int(row["cost rank"]),
            }
        coaches.append(coach)

    return {
        "seasons": f"{data_range[0]} to {data_range[1]}",
        "games": int(data_range[2]),
        "latest_game": data_range[3].isoformat(),  # the page says how current it is
        "audited_coaches": int(len(audit)),
        "close_game": {"max_margin": CLOSE_GAME_MAX_MARGIN, "max_seconds_left": CLOSE_GAME_MAX_SECONDS_LEFT},
        "situations": {"margins": SITUATION_MARGINS, "seconds": SITUATION_SECONDS},
        "game_prediction": matchup,
        "last_night": night, "min_games": min_games,
        "league_foul_trouble": league_foul_trouble_shares(connection),
        "coaches": coaches,
    }


def current_coaches(path: Path = HEAD_COACHES_PATH) -> dict[str, str]:
    """Each team's head coach at the end of the latest season: the one hired last, so an
    interim coach replaces the coach he took over from."""
    table = pd.read_csv(path)
    latest = table[table["season"] == table["season"].max()].sort_values("from_date")
    return latest.groupby("team")["coach_name"].last().to_dict()


def without_missing(value):
    """Replace NaN with None (null in the page), so missing numbers show as a dash."""
    if isinstance(value, dict):
        return {key: without_missing(item) for key, item in value.items()}
    if isinstance(value, list):
        return [without_missing(item) for item in value]
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def render(data: dict) -> str:
    # Escape "</" so no value in the data can end the embedding <script> tag early.
    embedded = json.dumps(without_missing(data), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    return TEMPLATE_PATH.read_text().replace("__SCOUT_DATA__", embedded)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    parser.add_argument("--render", action="store_true", help="only re-render the page from the cached results")
    args = parser.parse_args()

    if not args.render:
        with duckdb.connect(str(args.database), read_only=True) as connection:
            data = compute(connection)
        CACHE_PATH.write_text(json.dumps(data, indent=1))
        print(f"saved {CACHE_PATH.relative_to(REPO_ROOT)}")
    data = json.loads(CACHE_PATH.read_text())
    data["current_coaches"] = current_coaches()  # from the hand-kept table, so no refit is needed
    PAGE_PATH.parent.mkdir(exist_ok=True)
    PAGE_PATH.write_text(render(data))
    print(f"wrote {PAGE_PATH.relative_to(REPO_ROOT)} ({len(data['coaches'])} coaches)")


if __name__ == "__main__":
    main()
