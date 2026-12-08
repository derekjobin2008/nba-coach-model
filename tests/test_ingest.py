"""The downloader's choice of which games to save (no network needed)."""

from coachmodel.ingest import finished_game_ids


def row(game_id, result):
    return {"GAME_ID": game_id, "WL": result}


def test_only_games_with_a_result_for_both_teams_are_downloaded():
    games = [row("1", "W"), row("1", "L"),      # finished
             row("2", None), row("2", None),    # being played right now
             row("3", "W")]                     # the other team's row not listed yet
    assert finished_game_ids(games) == ["1"]
