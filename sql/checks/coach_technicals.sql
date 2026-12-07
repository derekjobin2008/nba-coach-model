-- Checks data/head_coaches.csv against a second NBA record: technical fouls called on
-- coaches, which the play-by-play logs by name and person id in a dated game. A technical
-- puts that person on one of the two benches that night, so it can confirm or contradict
-- the table's dates. One row per technical on a coach:
--   confirms        the table lists him as head coach of one of the two teams that night
--   contradicts     the table lists him as head coach of a team that did not play that night
--   date question   the table lists him as head coach of one of these teams in this season,
--                   but not on this date (fine for an assistant later promoted, or a coach
--                   fired and kept on; otherwise a from_date is wrong)
--   assistant       the table never lists him as a head coach of either team that season
-- Names are matched after dropping dots and "Jr", and through the NBA's coach id, which
-- joins nicknames to legal names (the play-by-play says "Glenn Rivers" for Doc Rivers).
WITH coach_ids AS (
    SELECT DISTINCT COACH_ID AS person_id,
           lower(replace(replace(COACH_NAME, '.', ''), ' Jr', '')) AS coach
    FROM read_json('data/raw/coaches/*.json')
),
stints AS (
    -- Each table row is a stint that runs until the team's next row that season.
    SELECT season, team, lower(replace(replace(coach_name, '.', ''), ' Jr', '')) AS coach,
           coach_name, from_date,
           coalesce(lead(from_date) OVER (PARTITION BY season, team ORDER BY from_date),
                    DATE '2100-01-01') AS until_date
    FROM read_csv('data/head_coaches.csv')
),
technicals AS (
    SELECT DISTINCT p.game_id, g.game_date, g.season, g.home_team, g.away_team,
           coalesce(ids.coach, lower(replace(replace(
               regexp_extract(p.description, '^(.+?) Foul:T\.FOUL', 1), '.', ''), ' Jr', ''))) AS coach
    FROM pbp AS p
    JOIN games AS g USING (game_id)
    LEFT JOIN coach_ids AS ids ON ids.person_id = p.person_id
    -- Coach technicals read "<full name> Foul:T.FOUL"; players' read "<last name> T.FOUL".
    WHERE p.description LIKE '% Foul:T.FOUL%'
)
SELECT t.game_date, t.season, t.home_team, t.away_team, t.coach,
       CASE
           WHEN EXISTS (SELECT 1 FROM stints s WHERE s.coach = t.coach AND s.season = t.season AND s.team IN (t.home_team, t.away_team)
                          AND t.game_date >= s.from_date AND t.game_date < s.until_date) THEN 'confirms'
           WHEN EXISTS (SELECT 1 FROM stints s WHERE s.coach = t.coach AND s.season = t.season AND s.team NOT IN (t.home_team, t.away_team)
                          AND t.game_date >= s.from_date AND t.game_date < s.until_date) THEN 'contradicts'
           WHEN EXISTS (SELECT 1 FROM stints s WHERE s.coach = t.coach AND s.team IN (t.home_team, t.away_team)
                          AND s.season = t.season) THEN 'date question'
           ELSE 'assistant'
       END AS verdict
FROM technicals AS t
ORDER BY t.game_date, t.coach
