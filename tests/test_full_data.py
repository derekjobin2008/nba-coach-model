"""Checks against the full downloaded database (data/coach.duckdb), using facts
anyone can look up. Skipped on a fresh clone until the data is downloaded and built."""

from pathlib import Path

import duckdb
import pandas as pd
import pytest

DATABASE_PATH = Path(__file__).resolve().parents[1] / "data" / "coach.duckdb"

pytestmark = pytest.mark.skipif(not DATABASE_PATH.exists(), reason="full database not built")


@pytest.fixture(scope="module")
def database():
    connection = duckdb.connect(str(DATABASE_PATH), read_only=True)
    yield connection
    connection.close()


def coach_record(database, season, coach_name):
    """Regular-season wins and losses for a coach with a given season's games."""
    return database.sql(f"""
        SELECT
            count(*) FILTER (WHERE (c.team_id = g.home_team_id) = (g.home_points > g.away_points)),
            count(*) FILTER (WHERE (c.team_id = g.home_team_id) <> (g.home_points > g.away_points))
        FROM game_coaches AS c JOIN games AS g USING (game_id)
        WHERE g.season = '{season}' AND g.season_type = 'Regular Season'
          AND c.coach_name = '{coach_name}'
    """).fetchone()


def season_is_complete(database, season):
    # Allow a few games missing (a download interrupted by the API quota can skip some).
    return database.sql(f"""
        SELECT count(DISTINCT game_id) >= 1225 FROM games JOIN pbp USING (game_id)
        WHERE season = '{season}' AND season_type = 'Regular Season'
    """).fetchone()[0]


@pytest.mark.parametrize(
    ("coach_name", "record_when_replaced"),
    [
        ("Mike Brown", (13, 18)),  # Kings, fired 2024-12-27
        ("Taylor Jenkins", (44, 29)),  # Grizzlies, fired 2025-03-28
        ("Michael Malone", (47, 32)),  # Nuggets, fired 2025-04-08
    ],
)
def test_fired_coaches_2024_25_records(database, coach_name, record_when_replaced):
    if not season_is_complete(database, "2024-25"):
        pytest.skip("2024-25 not fully downloaded")
    assert coach_record(database, "2024-25", coach_name) == record_when_replaced


def test_bucks_interim_record_2023_24(database):
    # Joe Prunty went 2-1 between Adrian Griffin's firing and Doc Rivers' debut.
    if not season_is_complete(database, "2023-24"):
        pytest.skip("2023-24 not fully downloaded")
    bucks_prunty = database.sql("""
        SELECT count(*) FROM game_coaches JOIN games USING (game_id)
        WHERE season = '2023-24' AND team = 'MIL' AND coach_name = 'Joe Prunty'
    """).fetchone()[0]
    assert bucks_prunty == 3


def test_roster_endpoint_agrees_with_head_coach_table(database):
    # The roster endpoint's snapshot is taken after the season, so for each team-season
    # it should name either a coach from our table for that season or the coach the
    # team had at the start of the next season (an off-season hire). Anything else
    # points to a mistake in data/head_coaches.csv. For the last season in the table
    # the off-season explanation cannot be checked (e.g. the 2025-26 snapshot already
    # shows the 2026 hires Taylor Jenkins at MIL and Jamahl Mosley at NOP), so only
    # seasons followed by another season in the table are checked.
    disagreements = database.sql("""
        WITH table_coaches AS (
            SELECT season, team, replace(coach_name, ' Jr.', '') AS coach
            FROM read_csv('data/head_coaches.csv')
        ),
        next_season_openers AS (
            SELECT season, team, replace(coach_name, ' Jr.', '') AS coach,
                   lead(coach_name) OVER (PARTITION BY team ORDER BY season) AS next_coach
            FROM read_csv('data/head_coaches.csv') WHERE note = 'opening coach'
        ),
        roster AS (
            SELECT r.SEASON_LABEL AS season, teams.team, replace(r.COACH_NAME, ' Jr.', '') AS coach
            FROM read_json('data/raw/coaches/*.json') AS r
            JOIN (SELECT DISTINCT home_team_id AS team_id, home_team AS team FROM games) AS teams
              ON teams.team_id = r.TEAM_ID
        )
        SELECT roster.season, roster.team, roster.coach
        FROM roster
        WHERE roster.season < (SELECT max(season) FROM table_coaches)
          AND NOT EXISTS (SELECT 1 FROM table_coaches AS t
                          WHERE t.season = roster.season AND t.team = roster.team AND t.coach = roster.coach)
          AND NOT EXISTS (SELECT 1 FROM next_season_openers AS n
                          WHERE n.season = roster.season AND n.team = roster.team
                            AND replace(n.next_coach, ' Jr.', '') = roster.coach)
    """).fetchall()
    assert disagreements == []


def test_coach_technicals_never_contradict_the_coach_table(database):
    # A second NBA record of who was on each bench: technical fouls called on coaches,
    # logged by name in a dated game. data/head_coaches.csv was written without a recorded
    # source, so a technical on a listed head coach must land in a game of the team the
    # table gives him that night ("contradicts"), and never in his team's games outside
    # his dates ("date question"). Assistants (never listed for either team) are skipped.
    query = (Path(__file__).resolve().parents[1] / "sql" / "checks" / "coach_technicals.sql").read_text()
    verdicts = database.sql(query).df()
    problems = verdicts[verdicts["verdict"].isin(["contradicts", "date question"])]
    assert problems.empty, problems.to_string()
    assert (verdicts["verdict"] == "confirms").sum() >= 500  # the check is really running


@pytest.mark.parametrize("model", ["models/lineup_segments", "models/foul_trouble_effects",
                                   "models/foul_trouble_coach_policy", "models/timeout_run_effects",
                                   "08_decision_state"])
def test_models_give_the_same_answer_every_run(database, model):
    # Regression: lineup segments, foul-trouble pieces and 3-minute runs read the score at
    # a clock moment that several plays can share (free throws), and the foul-trouble
    # queries ordered a player's fouls by time when he can foul twice in one second. Both
    # let the database pick arbitrarily: about 400 lineup segments' points, and some
    # players' foul counts, changed from one identical run to the next. Sums of decimals
    # may still differ in the last digits, so values are compared to 6 decimals; a rounded
    # column (decision_state's minutes) cannot hide behind that, so its sum is exact.
    query = (Path(__file__).resolve().parents[1] / "sql" / f"{model}.sql").read_text()
    query = query.split("CREATE OR REPLACE TABLE decision_state AS")[-1].rstrip().rstrip(";")

    def run():
        table = database.sql(query).df()
        table = table.apply(lambda column: column.map(tuple) if column.dtype == object else column)
        return table.round(6).sort_values(list(table.columns)).reset_index(drop=True)

    first = run()
    for _ in range(2):
        pd.testing.assert_frame_equal(run(), first)


def test_no_usable_timeouts_after_four_in_the_fourth_quarter(database):
    # A team may use at most 4 timeouts in the 4th quarter. The fixture games never reach
    # that limit, so planting a limit of 5 went unnoticed there (scripts/mutation_check.py).
    after_fourth, still_usable = database.sql("""
        WITH fourth_quarter AS (
            SELECT game_id, team_id, action_id,
                   row_number() OVER (PARTITION BY game_id, team_id ORDER BY action_id) AS number
            FROM decision_events WHERE event_type = 'timeout' AND period = 4
        )
        SELECT count(*), count(*) FILTER (WHERE s.timeouts_remaining > 0)
        FROM team_state AS s
        JOIN fourth_quarter AS f ON f.game_id = s.game_id AND f.team_id = s.team_id AND f.number = 4
        WHERE s.period = 4 AND s.action_id > f.action_id
    """).fetchone()
    assert after_fourth > 0 and still_usable == 0


def test_every_timeout_matches_the_nbas_own_running_count(database):
    # An independent re-count (validation plan, claim 3): each timeout's description carries the
    # league's count of the team's timeouts so far ("Reg.4" = its fourth, and "Short 1" = its
    # first short timeout, seen in 2026-27). Our rows, after dropping coach's challenges and
    # officials' timeouts, must number them 1, 2, 3, ... with no gap, extra or missing one.
    # The league's own numbering slips now and then: a count jumps by two and the next timeout
    # repeats it, as when the Timberwolves' 5th timeout in 0022500232 is written "Full 6" and the
    # 6th "Full 6" again (13 such team-games by 2026-12-07, nearly all with two timeouts close
    # together late in a game). The totals still match, so those must match exactly and slips
    # stay rare.
    team_games, wrong_totals, mismatched_games = database.sql("""
        WITH numbered AS (
            SELECT game_id, team_id,
                   team_timeouts_used + coalesce(CAST(nullif(regexp_extract(description, 'Short (\\d+)', 1), '') AS INTEGER), 0)
                       AS team_timeouts_used,
                   row_number() OVER (PARTITION BY game_id, team_id ORDER BY action_id) AS our_count
            FROM decision_events WHERE event_type = 'timeout'
        ),
        per_team_game AS (
            SELECT game_id, max(team_timeouts_used) AS league_total, max(our_count) AS our_total,
                   bool_or(team_timeouts_used IS DISTINCT FROM our_count) AS any_mismatch
            FROM numbered GROUP BY game_id, team_id
        )
        SELECT count(*), count(*) FILTER (WHERE league_total IS DISTINCT FROM our_total),
               count(*) FILTER (WHERE any_mismatch)
        FROM per_team_game
    """).fetchone()
    assert team_games > 12000 and wrong_totals == 0 and mismatched_games < 0.01 * team_games


def test_timeouts_at_a_tv_break_that_count_as_coach_calls_are_a_small_share_for_every_coach(database):
    # The scorer forces a timeout at the first dead ball under 7:00 (charged to the home team) and
    # under 3:00 (charged to the other team) when none has been taken. The flag follows that rule,
    # so a visiting team's first timeout under 7:00, or the same team taking both, counts as a coach
    # call even though it lands at the same TV break (checked 2026-12-06: a median 21 to 25 seconds
    # after the mark either way). Fine while it is a small, even share of each coach's calls:
    # 1.4% to 5.3% on 2021-22 to 2025-26, moving no coach more than about a point against the rest.
    shares = database.sql("""
        WITH numbered AS (
            SELECT d.*, row_number() OVER w AS number, first_value(team_id) OVER w AS first_team
            FROM decision_events AS d WHERE event_type = 'timeout' AND period <= 4
            WINDOW w AS (PARTITION BY game_id, period ORDER BY action_id)
        ),
        calls AS (
            SELECT game_id, team_id, NOT likely_mandatory AS coach_call,
                   NOT likely_mandatory AND ((number = 1 AND period_seconds_left < 420)
                                            OR (number = 2 AND period_seconds_left < 180)) AS at_tv_break
            FROM numbered
        )
        SELECT coach_name, count(*) FILTER (WHERE at_tv_break) / count(*) FILTER (WHERE coach_call) AS share
        FROM calls JOIN game_coaches USING (game_id, team_id)
        GROUP BY coach_name HAVING count(DISTINCT game_id) >= 82
    """).df()
    assert len(shares) > 40 and shares["share"].max() < 0.07


def test_an_officials_timeout_is_never_a_coach_decision(database):
    # 2026-12-07: the first "Timeout: Official" in the data (2026-27) carries no team count and
    # stopped the database build; it is the referees' timeout, not a coach's.
    officials, counted = database.sql("""
        SELECT count(*), count(*) FILTER (WHERE d.action_id IS NOT NULL)
        FROM pbp AS p LEFT JOIN decision_events AS d USING (game_id, action_id)
        WHERE p.action_type = 'Timeout' AND p.sub_type = 'Official'
    """).fetchone()
    assert officials >= 1 and counted == 0


@pytest.mark.parametrize(
    ("coach_name", "record_when_replaced"),
    [
        ("Doug Christie", (2, 19)),  # Kings, fired 2026-12-03
        ("Brian Keefe", (7, 13)),  # Wizards, fired 2026-11-28
    ],
)
def test_fired_coaches_2026_27_records(database, coach_name, record_when_replaced):
    assert coach_record(database, "2026-27", coach_name) == record_when_replaced
