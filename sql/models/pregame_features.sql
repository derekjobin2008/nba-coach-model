-- One row per regular-season game with what was known about both teams before tip-off:
-- each team's record and point margin in the season's earlier games (from
-- team_rating_inputs, which never looks at the game itself or later games) and its average
-- margin over the whole previous season. The result (home_won, final_home_margin) is only
-- for fitting on earlier seasons and scoring.
WITH team_results AS (
    SELECT game_id, season, game_date, home_team_id AS team_id, home_points > away_points AS won
    FROM games WHERE season_type = 'Regular Season'
    UNION ALL
    SELECT game_id, season, game_date, away_team_id, away_points > home_points
    FROM games WHERE season_type = 'Regular Season'
),
wins_before AS (
    -- Wins in the season's earlier games: the frame ends one row before this game.
    SELECT game_id, team_id,
           coalesce(sum(CAST(won AS INTEGER)) OVER earlier, 0) AS wins_before
    FROM team_results
    WINDOW earlier AS (PARTITION BY team_id, season ORDER BY game_date, game_id
                       ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
)
SELECT
    g.game_id, g.season, g.game_date,
    home.games_before AS home_games_before, home_wins.wins_before AS home_wins_before,
    home.margin_before AS home_margin_before, home.previous_season_margin AS home_previous_season_margin,
    away.games_before AS away_games_before, away_wins.wins_before AS away_wins_before,
    away.margin_before AS away_margin_before, away.previous_season_margin AS away_previous_season_margin,
    g.home_points - g.away_points AS final_home_margin,
    CAST(g.home_points > g.away_points AS INTEGER) AS home_won
FROM games AS g
JOIN team_rating_inputs AS home ON home.game_id = g.game_id AND home.team_id = g.home_team_id
JOIN team_rating_inputs AS away ON away.game_id = g.game_id AND away.team_id = g.away_team_id
JOIN wins_before AS home_wins ON home_wins.game_id = g.game_id AND home_wins.team_id = g.home_team_id
JOIN wins_before AS away_wins ON away_wins.game_id = g.game_id AND away_wins.team_id = g.away_team_id
WHERE g.season_type = 'Regular Season'
ORDER BY g.game_date, g.game_id
