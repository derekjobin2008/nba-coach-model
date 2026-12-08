# Data sources

## `head_coaches.csv`

Each team's head coach per regular season, 2021-22 to 2026-27: the opening coach, plus one
row for every in-season change (firing, interim, leave), with the date he took over.

**Where it came from:** written by Claude in a session on 2026-10-12 (commit `5dbfc12`),
from what it knew of public reporting on coaching changes. No source was recorded for any
row, so the original source is unknown. It is not copied from any one site.

**How it is checked**, against two records from the NBA's own stats site that are already
in `data/raw/`:

1. The NBA's season snapshot of each team's head coach (`data/raw/coaches/`, taken after
   the season, so it names the last coach or an off-season hire).
   `tests/test_full_data.py::test_roster_endpoint_agrees_with_head_coach_table`.
2. Technical fouls called on coaches in the play-by-play, which name a coach in a dated
   game (`sql/checks/coach_technicals.sql`). A technical on a listed head coach must fall in
   a game of the team the table gives him that night.
   `tests/test_full_data.py::test_coach_technicals_never_contradict_the_coach_table`.

`python -m coachmodel.coach_table_check` prints the result and writes one row per stint to
`reports/coach_table_check.csv`.

**Result (2026-12-05):** no record contradicts the table. 592 technicals on coaches confirm
148 of its 164 stints (11,572 of 12,300 games); the season snapshot names 11 more. The
other five stints, 120 games, were checked against public reporting on 2026-12-05 and match it:

| Season | Team | Coach | From | Games | Reporting |
|---|---|---|---|---|---|
| 2022-23 | ATL | Joe Prunty (interim) | 2023-02-22 | 2 | McMillan fired 2023-02-21, Prunty interim: [Hawks](https://www.nba.com/hawks/news/nate-mcmillan-relieved-of-head-coaching-duties) |
| 2023-24 | BKN | Kevin Ollie (interim) | 2024-02-19 | 28 | Vaughn fired 2024-02-19 at the All-Star break, Ollie interim: [Nets](https://www.nba.com/nets/news/brooklyn-nets-relieve-jacque-vaughn-of-coaching-duties), [CBS Sports](https://www.cbssports.com/nba/news/nets-promote-kevin-ollie-to-interim-head-coach-after-firing-jacque-vaughn-per-report) |
| 2023-24 | MIL | Joe Prunty (interim) | 2024-01-23 | 3 | Griffin fired 2024-01-23, Prunty interim until Rivers's first game 2024-01-29 at Denver: [CBS Sports](https://www.cbssports.com/nba/news/bucks-fire-coach-adrian-griffin-after-43-games-reportedly-eyeing-doc-rivers-as-potential-replacement) (one source for the first-game date) |
| 2024-25 | SAS | Gregg Popovich | 2024-10-01 | 5 | Stroke on 2024-11-02; Mitch Johnson coached the last 77 games: [NBA.com](https://www.nba.com/news/spurs-gregg-popovich-mitch-johnson-introductory-news-conference) (the table gives 2-3 and 32-45, which add up to the Spurs' 34-48) |
| 2025-26 | MIL | Doc Rivers | 2025-10-01 | 82 | Coached the whole season, stepped down 2026-04-13 after 32-50 (the table's record too): [Bucks](https://www.nba.com/bucks/news/doc-rivers-steps-down-as-milwaukee-bucks-head-coach) |

**2026-27, the season in progress (added 2026-12-07):** each team's opening coach comes from
the NBA's own team rosters for the season (`data/raw/coaches/2026-27.json`, read 2026-12-07),
which list the coach on the bench now. Two teams had already changed coaches, listed as
interim, so their rows were written by hand from public reporting:

| Team | Change | Reporting |
|---|---|---|
| SAC | Doug Christie fired 2026-12-03 after 2-19; Mike Woodson interim, first game at Denver (2026-12-06 in the NBA data; one report says 12-07) | [ESPN](https://www.espn.com/nba/story/_/id/50676360/sources-kings-fire-doug-christie-2-19-start-season), [Fox Sports](https://www.foxsports.com/articles/nba/kings-fire-coach-doug-christie-after-a-219-start-name-mike-woodson-as-interim-coach) |
| WAS | Brian Keefe fired 2026-11-28 after 7-13; Adam Caporn interim | [Wizards](https://www.nba.com/wizards/news/wizards-relieve-brian-keefe-of-coaching-duties), [ESPN](https://www.espn.com/nba/story/_/id/50629103/wizards-fire-head-coach-brian-keefe-sources-say) |

From now on `python -m coachmodel.coach_table_update --season 2026-27` (part of
`scripts/daily_update.sh`) adds a row when a team's roster names a new coach, dated the day it
was seen, and leaves an interim coach on a team with no row for a person to fill in.

What neither record pins down: the exact day of a mid-season change. A technical only shows
a coach was on the bench that night, so a change date could be off by the games between
the last technical on one coach and the first on the next.

**Terms:** coach names and dates are facts from public reporting. The MIT License in
`LICENSE` covers the code, not this file's contents.

## `raw/` and `coach.duckdb`

Downloaded from the NBA's public stats site with `nba_api` (`python -m coachmodel.ingest`),
then built with `python -m coachmodel.build_db`. Not in git. The NBA's terms of use for this
data have not been read yet (Derek, 2026-12-02); see `PLAN.md`.
