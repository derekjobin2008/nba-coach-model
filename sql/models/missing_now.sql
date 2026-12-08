-- Who missed each team's latest game, for the Who would win card: one row per team and per
-- player in its rotation going into its NEXT game, from the latest regular season. The
-- rotation is everyone who played in the team's last RECENT_GAMES games (the same rule as
-- missing_players.sql, with the next game in place of a played one); usual_minutes is his
-- average over those games, and played_last_game says whether he got on the court in the
-- team's latest game. A player whose latest game this season was for another team has been
-- traded away and is left out: he is not missing, he is gone.
WITH latest AS (
    SELECT max(season) AS season FROM games WHERE season_type = 'Regular Season'
),
team_games AS (
    SELECT game_id, game_date, home_team_id AS team_id, home_team AS team
    FROM games JOIN latest USING (season) WHERE season_type = 'Regular Season'
    UNION ALL
    SELECT game_id, game_date, away_team_id, away_team
    FROM games JOIN latest USING (season) WHERE season_type = 'Regular Season'
),
numbered AS (
    SELECT *, row_number() OVER (PARTITION BY team_id ORDER BY game_date, game_id) AS game_number
    FROM team_games
),
games_played AS (
    SELECT team_id, team, max(game_number) AS games_played FROM numbered GROUP BY ALL
),
player_minutes AS (
    SELECT game_id, team_id, person_id, sum(end_seconds - start_seconds) / 60 AS minutes
    FROM stints GROUP BY ALL
),
rotation AS (
    SELECT numbered.team_id, minutes.person_id,
           sum(minutes.minutes) / least(games_played.games_played, {recent_games}) AS usual_minutes,
           bool_or(numbered.game_number = games_played.games_played) AS played_last_game
    FROM numbered
    JOIN games_played USING (team_id)
    JOIN player_minutes AS minutes ON minutes.game_id = numbered.game_id AND minutes.team_id = numbered.team_id
    WHERE numbered.game_number > games_played.games_played - {recent_games}
    GROUP BY numbered.team_id, minutes.person_id, games_played.games_played
),
current_team AS (
    -- The team each player last played for this season.
    SELECT minutes.person_id, arg_max(minutes.team_id, numbered.game_date) AS team_id
    FROM player_minutes AS minutes
    JOIN numbered ON numbered.game_id = minutes.game_id AND numbered.team_id = minutes.team_id
    GROUP BY minutes.person_id
)
SELECT games_played.team, rotation.person_id, rotation.usual_minutes, rotation.played_last_game
FROM rotation
JOIN games_played USING (team_id)
JOIN current_team USING (person_id, team_id)
ORDER BY games_played.team, rotation.usual_minutes DESC
