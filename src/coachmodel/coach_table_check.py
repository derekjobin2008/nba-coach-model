"""How much of data/head_coaches.csv a second NBA record confirms.

The table was written without a recorded source. The NBA's play-by-play logs technical
fouls called on coaches by name in dated games (sql/checks/coach_technicals.sql), which
confirms or contradicts each coaching stint the table lists. This prints the verdicts and
writes one row per stint, with how many technicals confirm it and whether the NBA's
season snapshot of head coaches names him, to
reports/coach_table_check.csv. tests/test_full_data.py fails on any contradiction.

Usage:
    python -m coachmodel.coach_table_check
"""

import argparse
from pathlib import Path

import duckdb

from coachmodel.build_db import DATABASE_PATH, REPO_ROOT

CHECK_SQL = REPO_ROOT / "sql" / "checks" / "coach_technicals.sql"
RESULTS_PATH = REPO_ROOT / "reports" / "coach_table_check.csv"

STINTS_SQL = """
    -- Each table row is a stint that runs until the team's next row that season; count its
    -- regular-season games and the technicals that confirm it.
    WITH stints AS (
        SELECT season, team, coach_name, from_date, note,
               lower(replace(replace(coach_name, '.', ''), ' Jr', '')) AS coach,
               coalesce(lead(from_date) OVER (PARTITION BY season, team ORDER BY from_date),
                        DATE '2100-01-01') AS until_date
        FROM read_csv('data/head_coaches.csv')
    ),
    stint_games AS (
        SELECT s.season, s.team, s.from_date, count(*) AS games
        FROM stints AS s
        JOIN games AS g
          ON g.season = s.season AND g.season_type = 'Regular Season'
         AND s.team IN (g.home_team, g.away_team)
         AND g.game_date >= s.from_date AND g.game_date < s.until_date
        GROUP BY ALL
    ),
    roster AS (
        -- The NBA's post-season snapshot of each team's head coach (data/raw/coaches).
        SELECT DISTINCT r.SEASON_LABEL AS season, teams.team,
               lower(replace(replace(r.COACH_NAME, '.', ''), ' Jr', '')) AS coach
        FROM read_json('data/raw/coaches/*.json') AS r
        JOIN (SELECT DISTINCT home_team_id AS team_id, home_team AS team FROM games) AS teams
          ON teams.team_id = r.TEAM_ID
    )
    SELECT s.season, s.team, s.coach_name, s.from_date, s.note, coalesce(sg.games, 0) AS games,
           count(v.coach) AS confirming_technicals, min(v.game_date) AS first_confirmed,
           roster.coach IS NOT NULL AS in_season_snapshot
    FROM stints AS s
    LEFT JOIN roster USING (season, team, coach)
    LEFT JOIN stint_games AS sg USING (season, team, from_date)
    LEFT JOIN verdicts AS v
      ON v.verdict = 'confirms' AND v.season = s.season AND v.coach = s.coach
     AND s.team IN (v.home_team, v.away_team)
     AND v.game_date >= s.from_date AND v.game_date < s.until_date
    GROUP BY ALL
    ORDER BY s.season, s.team, s.from_date
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    args = parser.parse_args()
    with duckdb.connect(str(args.database), read_only=True) as connection:
        connection.execute(f"CREATE TEMP TABLE verdicts AS {CHECK_SQL.read_text()}")
        verdicts = connection.sql("SELECT verdict, count(*) AS technicals FROM verdicts GROUP BY ALL ORDER BY 2 DESC").df()
        stints = connection.sql(STINTS_SQL).df()

    print("technicals called on coaches, by verdict:")
    print(verdicts.to_string(index=False))
    confirmed = stints["confirming_technicals"] > 0
    print(f"\n{confirmed.sum()} of {len(stints)} stints confirmed, covering "
          f"{stints.loc[confirmed, 'games'].sum():,} of {stints['games'].sum():,} games")
    neither = ~confirmed & ~stints["in_season_snapshot"]
    print(f"{(~confirmed & stints['in_season_snapshot']).sum()} more named in the NBA's season snapshot; "
          f"{neither.sum()} stints ({stints.loc[neither, 'games'].sum():,} games) confirmed by neither:")
    print(stints.loc[neither, ["season", "team", "coach_name", "from_date", "games", "note"]].to_string(index=False))
    stints.to_csv(RESULTS_PATH, index=False)
    print(f"\nper-stint table saved to {RESULTS_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
