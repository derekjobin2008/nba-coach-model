-- Who was missing: one row per regular-season team game and per player in that team's
-- recent rotation. A team's rotation going into a game is everyone who played for it in
-- its RECENT_GAMES previous games this season; usual_minutes is his average over those
-- games (a game he sat out counts as 0), played says whether he got on the court in
-- this game, and played_previous_game whether he did in the team's game before it (what a
-- forecaster without an injury report can see: whoever sat out last time may still be out).
-- A rotation player who did not play was missing: injured, resting, suspended or traded
-- away. Only the team's earlier games set the rotation, so a player's own
-- minutes in this game never feed his usual minutes.
WITH team_games AS (
    SELECT game_id, season, home_team_id AS team_id, game_date FROM games WHERE season_type = 'Regular Season'
    UNION ALL
    SELECT game_id, season, away_team_id, game_date FROM games WHERE season_type = 'Regular Season'
),
numbered AS (
    -- The team's nth game of the season.
    SELECT *, row_number() OVER (PARTITION BY team_id, season ORDER BY game_date, game_id) AS game_number
    FROM team_games
),
player_minutes AS (
    SELECT game_id, team_id, person_id, sum(end_seconds - start_seconds) / 60 AS minutes
    FROM stints GROUP BY ALL
),
rotation AS (
    -- For each game, every player's minutes summed over the team's previous RECENT_GAMES
    -- games (a range join on the game number), and how many earlier games there were.
    SELECT this.game_id, this.team_id, minutes.person_id,
           bool_or(earlier.game_number = this.game_number - 1) AS played_previous_game,
           sum(minutes.minutes) / least(this.game_number - 1, {recent_games}) AS usual_minutes
    FROM numbered AS this
    JOIN numbered AS earlier
      ON earlier.team_id = this.team_id AND earlier.season = this.season
     AND earlier.game_number BETWEEN this.game_number - {recent_games} AND this.game_number - 1
    JOIN player_minutes AS minutes ON minutes.game_id = earlier.game_id AND minutes.team_id = earlier.team_id
    GROUP BY this.game_id, this.team_id, this.game_number, minutes.person_id
)
SELECT rotation.game_id, rotation.team_id, rotation.person_id, rotation.usual_minutes,
       played.person_id IS NOT NULL AS played, rotation.played_previous_game
FROM rotation
LEFT JOIN player_minutes AS played
  ON played.game_id = rotation.game_id AND played.team_id = rotation.team_id
 AND played.person_id = rotation.person_id
ORDER BY rotation.game_id, rotation.team_id, rotation.usual_minutes DESC
