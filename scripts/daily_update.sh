#!/bin/sh
# The morning update for a season in progress: last night's games in, the page rebuilt.
#
#   1. download any finished games not saved yet, and today's player and coach lists
#   2. add a row to data/head_coaches.csv if a team's head coach changed
#   3. rebuild the database and refit the page's models (about 45 minutes)
#   4. run the tests; stop here if any fail, so a broken page is never saved or published
#   5. commit the new page and coach table and push them to the course repository
#   6. publish to the public repository only when run with --publish
#
# Usage: scripts/daily_update.sh [--publish]   (season from SEASON, default 2026-27)
set -eu

season="${SEASON:-2026-27}"
publish=no
[ "${1:-}" = "--publish" ] && publish=yes

cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH=src
python=.venv/bin/python

$python -m coachmodel.ingest --season "$season" --refresh
$python -m coachmodel.coach_table_update --season "$season"
$python -m coachmodel.build_db
$python -m coachmodel.scout_report
.venv/bin/pytest -q

latest=$($python -c "import json; print(json.load(open('data/scout_data.json'))['latest_game'])")
git add docs/index.html data/head_coaches.csv
if git diff --cached --quiet; then
    echo "nothing new since the last update"
    exit 0
fi
git commit -q -m "Daily update: games through $latest"
git push -q origin main
if [ "$publish" = yes ]; then
    scripts/publish_public.sh "Daily update: games through $latest"
fi
echo "updated through $latest"
