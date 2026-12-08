"""Keep data/head_coaches.csv current during a season, from the NBA's own team rosters.

For a season in progress the roster endpoint names each team's head coach today (saved by
`ingest --refresh`). A team with no row for the season gets an opening-coach row; a team
whose roster names someone other than the table's latest coach gets a new row dated the day
the change was seen. The exact day of a firing is not in the roster, so a change counts from
the day this runs: games between the change and that day stay with the previous coach until
someone corrects the date by hand (the note says so).

Usage:
    python -m coachmodel.coach_table_update --season 2026-27
"""

import argparse
import csv
import datetime
import json
from pathlib import Path

from coachmodel.build_db import REPO_ROOT

TABLE_PATH = REPO_ROOT / "data" / "head_coaches.csv"
RAW_DIR = REPO_ROOT / "data" / "raw"
FIELDS = ["season", "team", "coach_name", "from_date", "note"]


def same_coach(first: str, second: str) -> bool:
    """Names as the table and the roster write them ("Wes Unseld Jr." vs "Wes Unseld")."""
    def plain(name):
        return name.replace(" Jr.", "").replace(".", "").lower().strip()
    return plain(first) == plain(second)


def new_rows(table: list[dict], roster: dict[str, str], season: str, today: datetime.date,
             interim: frozenset = frozenset()) -> tuple[list[dict], list[str]]:
    """Rows to add so the table's latest coach for each team this season is the roster's, and
    teams that need a person: an interim coach on a team with no row this season means the
    season's opening coach and the day he left are unknown, and guessing would give his games
    to the wrong man."""
    latest = {}
    for row in sorted((row for row in table if row["season"] == season), key=lambda row: row["from_date"]):
        latest[row["team"]] = row["coach_name"]
    rows, needs_a_person = [], []
    for team, coach in sorted(roster.items()):
        if team not in latest and team in interim:
            needs_a_person.append(f"{team}: interim coach {coach}; add the opening coach and the change by hand")
        elif team not in latest:
            rows.append({"season": season, "team": team, "coach_name": coach,
                         "from_date": f"{season[:4]}-10-01", "note": "opening coach"})
        elif not same_coach(latest[team], coach):
            rows.append({"season": season, "team": team, "coach_name": coach, "from_date": today.isoformat(),
                         "note": f"change seen in the NBA team roster on {today.isoformat()}; exact date not checked"})
    return rows, needs_a_person


def roster_head_coaches(season: str) -> tuple[dict[str, str], frozenset]:
    """Team abbreviation -> head coach, from the saved roster and game list, and the teams
    whose head coach is listed as interim."""
    coaches = json.loads((RAW_DIR / "coaches" / f"{season}.json").read_text())
    games = json.loads((RAW_DIR / "games" / f"{season}_Regular_Season.json").read_text())
    abbreviation = {row["TEAM_ID"]: row["TEAM_ABBREVIATION"] for row in games}
    listed = [row for row in coaches if row["TEAM_ID"] in abbreviation]
    return ({abbreviation[row["TEAM_ID"]]: row["COACH_NAME"] for row in listed},
            frozenset(abbreviation[row["TEAM_ID"]] for row in listed if row["COACH_TYPE"] == "Interim Head Coach"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--season", required=True, help='e.g. "2026-27"')
    parser.add_argument("--table", type=Path, default=TABLE_PATH)
    args = parser.parse_args()

    with args.table.open(newline="") as file:
        table = list(csv.DictReader(file))
    roster, interim = roster_head_coaches(args.season)
    rows, needs_a_person = new_rows(table, roster, args.season, datetime.date.today(), interim)
    for message in needs_a_person:
        print("NEEDS A PERSON:", message)
    if not rows:
        print(f"{args.table.name}: no new rows for {args.season}")
        return
    with args.table.open("a", newline="") as file:
        csv.DictWriter(file, FIELDS).writerows(rows)
    for row in rows:
        print(f"added {row['team']} {row['coach_name']} from {row['from_date']} ({row['note']})")


if __name__ == "__main__":
    main()
