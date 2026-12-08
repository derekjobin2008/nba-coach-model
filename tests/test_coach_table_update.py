"""Keeping the head-coach table current from the NBA's rosters (made-up rosters, no network)."""

import datetime

from coachmodel.coach_table_update import new_rows

TODAY = datetime.date(2026, 12, 7)
LAST_SEASON = [{"season": "2025-26", "team": "MIL", "coach_name": "Doc Rivers", "from_date": "2025-10-01", "note": "opening coach"}]


def test_a_new_season_gets_each_teams_opening_coach():
    rows, _ = new_rows(LAST_SEASON, {"MIL": "Taylor Jenkins"}, "2026-27", TODAY)
    assert rows == [{"season": "2026-27", "team": "MIL", "coach_name": "Taylor Jenkins",
                     "from_date": "2026-10-01", "note": "opening coach"}]


def test_a_coach_change_is_added_from_the_day_it_is_seen():
    table = LAST_SEASON + new_rows(LAST_SEASON, {"MIL": "Taylor Jenkins"}, "2026-27", TODAY)[0]
    [change], _ = new_rows(table, {"MIL": "Interim Coach"}, "2026-27", datetime.date(2027, 1, 15))
    assert change["from_date"] == "2027-01-15" and "exact date not checked" in change["note"]


def test_the_same_coach_written_differently_is_not_a_change():
    table = [{"season": "2026-27", "team": "WAS", "coach_name": "Wes Unseld Jr.", "from_date": "2026-10-01", "note": "opening coach"}]
    assert new_rows(table, {"WAS": "Wes Unseld"}, "2026-27", TODAY) == ([], [])


def test_an_interim_coach_with_no_opening_coach_is_left_for_a_person():
    # 2026-12-07: Sacramento and Washington had already fired their opening coaches; giving the
    # interim the whole season would have credited him with games he never coached.
    rows, needs_a_person = new_rows(LAST_SEASON, {"SAC": "Mike Woodson"}, "2026-27", TODAY, frozenset({"SAC"}))
    assert rows == [] and "SAC" in needs_a_person[0]
