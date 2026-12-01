"""Break it on purpose: plant one realistic bug at a time and check the tests catch it.

A test suite that passes proves little unless it can fail. Each mutation below is a bug
someone could plausibly write (a flipped comparison, a dropped term, a reverted fix).
For each one this script edits the file, runs the test suite, records whether any test
failed, and puts the file back exactly as it was, even if the run is interrupted. A
mutation that survives (every test still passes) marks a gap in the tests.

Results go to reports/mutation_check.csv.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/mutation_check.py
"""

import csv
import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = REPO_ROOT / "reports" / "mutation_check.csv"


@dataclass(frozen=True)
class Mutation:
    name: str
    path: str
    before: str
    after: str


MUTATIONS = [
    Mutation("4th-quarter timeout limit 4 -> 5", "sql/07_team_state.sql",
             "4 - coalesce(timeouts_before.used_in_fourth, 0)", "5 - coalesce(timeouts_before.used_in_fourth, 0)"),
    Mutation("lineup score read at the first play of a moment, not the last", "sql/models/lineup_segments.sql",
             "arg_max(score_home, action_id) AS score_home, arg_max(score_away, action_id) AS score_away",
             "arg_min(score_home, action_id) AS score_home, arg_min(score_away, action_id) AS score_away"),
    Mutation("fouls ordered by time again (the run-to-run bug)", "sql/models/foul_trouble_coach_policy.sql",
             "PARTITION BY ft.game_id, ft.person_id ORDER BY ft.action_id", "PARTITION BY ft.game_id, ft.person_id ORDER BY ft.t"),
    Mutation("RAPM segments weighted by minutes only", "src/coachmodel/player_value.py",
             "weights = minutes ** 2 / np.maximum(minutes, MIN_SEGMENT_MINUTES)", "weights = minutes"),
    Mutation("starter helps the other team in the MDP", "src/coachmodel/foul_trouble.py",
             "return late * self.value_per_48 / GAME_MINUTES", "return -late * self.value_per_48 / GAME_MINUTES"),
    Mutation("range check counts one-game coaches again", "src/coachmodel/range_check.py",
             "MIN_TEST_GAMES = 10", "MIN_TEST_GAMES = 1"),
    Mutation("One season range drops the season-to-season drift", "src/coachmodel/coach_effects.py",
             "return tendency, np.sqrt(tendency ** 2 + SEASON_DRIFT_SD[task_name] ** 2)", "return tendency, tendency"),
    Mutation("range low end shifted the wrong way", "src/coachmodel/coach_effects.py",
             '"low": ratio(-1.96 * spread),', '"low": ratio(-0.96 * spread),'),
    Mutation("close game widened to 50 points", "src/coachmodel/scout_report.py",
             '& (rows["abs_score_margin"] <= CLOSE_GAME_MAX_MARGIN))', '& (rows["abs_score_margin"] <= 10 * CLOSE_GAME_MAX_MARGIN))'),
    Mutation("tile says more when he makes fewer", "src/coachmodel/scout_template.html",
             '`${stats.ratio >= 1 ? "more" : "fewer"} ${noun} than an average coach`',
             '`${stats.ratio >= 1 ? "fewer" : "more"} ${noun} than an average coach`'),
    Mutation("tile calls a habit real from the wrong end of the range", "src/coachmodel/scout_template.html",
             "  const clearlyMore = stats.tendency_low > 1, clearlyFewer = stats.tendency_high < 1;\n  const change",
             "  const clearlyMore = stats.tendency_high > 1, clearlyFewer = stats.tendency_high < 1;\n  const change"),
    Mutation("moves tag flipped (more vs less often than the league)", "src/coachmodel/scout_template.html",
             '`${gap > 0 ? "more" : "less"} often than the league`', '`${gap > 0 ? "less" : "more"} often than the league`'),
]


def run_tests() -> tuple[bool, str]:
    """True when every test passes; with the first failing test's name otherwise."""
    result = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"],
                            cwd=REPO_ROOT, capture_output=True, text=True)
    failed = [line for line in result.stdout.splitlines() if line.startswith("FAILED")]
    return result.returncode == 0, failed[0].split(" ")[1] if failed else ""


def check(mutation: Mutation) -> tuple[bool, str]:
    path = REPO_ROOT / mutation.path
    original = path.read_text()
    if original.count(mutation.before) != 1:
        raise ValueError(f"{mutation.name}: the text to change is not in {mutation.path} exactly once")
    try:
        path.write_text(original.replace(mutation.before, mutation.after))
        passed, caught_by = run_tests()
    finally:
        path.write_text(original)
    return not passed, caught_by


def main() -> None:
    clean, _ = run_tests()
    if not clean:
        sys.exit("the tests fail before any mutation; fix them first")
    rows = []
    for mutation in MUTATIONS:
        caught, caught_by = check(mutation)
        print(f"{'caught  ' if caught else 'SURVIVED'} {mutation.name}" + (f"  ({caught_by})" if caught_by else ""), flush=True)
        rows.append({"date": date.today().isoformat(), "mutation": mutation.name, "file": mutation.path,
                     "caught": caught, "caught_by": caught_by})
    with RESULTS_PATH.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{sum(row['caught'] for row in rows)} of {len(rows)} caught; saved to {RESULTS_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
