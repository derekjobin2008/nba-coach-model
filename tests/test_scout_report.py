"""The scout page: data is embedded safely, and the page's own JavaScript, run against a
tiny fake browser, shows the sentences a classmate reads."""

import json
import math
import os
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from coachmodel import scout_report
from coachmodel.coach_effects import LEVEL_COLUMNS, GroupEffects
from coachmodel.scout_report import habit_seasons, latest_close_game, render, seasons_for_page, without_missing

FAKE_BROWSER = """
class Node {
  constructor(tag) { this.tag = tag; this.children = []; this.attributes = {}; this._text = ""; this.listeners = {}; }
  // Like a real browser: values become strings, and node.attributes[name] is an Attr object, not
  // the value. (Code that compared node.attributes["data-coach"] to a name passed here while it
  // was broken in every real browser.)
  setAttribute(key, value) { this.attributes[key] = {name: key, value: String(value)}; }
  getAttribute(key) { return key in this.attributes ? this.attributes[key].value : null; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = [...nodes]; }
  addEventListener(event, handler) { this.listeners[event] = handler; }
  scrollIntoView() { scrolledTo.push(this); }
  set textContent(value) { this._text = value; }
  get textContent() { return this._text + this.children.map(child => child.textContent).join(" "); }
}
const scrolledTo = [];
const nodes = {"data-line": new Node("p"), "current-coaches": new Node("div"), "former-coaches": new Node("div"),
               "former-group": new Node("details"), "former-summary": new Node("summary"),
               "picker": new Node("div"), "show-all": new Node("button"),
               "card": new Node("article"), "matchup": new Node("section"),
               "standouts": new Node("section"), "standout-grid": new Node("div"), "last-night": new Node("section"), "last-night-title": new Node("h2"), "night-list": new Node("div"), "night-note": new Node("p"),
               "league-map": new Node("section"), "map-frame": new Node("div")};
nodes.picker.setAttribute("class", "picker");  // as in the page's HTML
function clickCoach(name) {
  [...nodes["current-coaches"].children, ...nodes["former-coaches"].children]
    .find(box => box.getAttribute("data-coach") === name).listeners.click();
}
globalThis.document = {createElement: tag => new Node(tag), getElementById: id => nodes[id]};
globalThis.history = {replaceState() {}};
globalThis.location = {hash: process.env.PAGE_HASH || ""};
"""


def coach(name, timeout_ratio, foul_trouble, likely_moves=None, team="DEN", seasons="2021-22 to 2024-25", games=300):
    return {"name": name, "games": games,
            "teams": [{"team": team, "games": games, "seasons": seasons,
                       "timeout_ratio": timeout_ratio, "substitution_ratio": None}],
            "timeouts": {"ratio": timeout_ratio, "low": timeout_ratio - 0.3, "high": timeout_ratio + 0.3,
                         "tendency_low": timeout_ratio - 0.06, "tendency_high": timeout_ratio + 0.06, "decisions": 900},
            "substitutions": {"ratio": 0.9, "low": 0.6, "high": 1.2, "tendency_low": 0.95, "tendency_high": 1.05,
                              "decisions": 5000},
            "likely_moves": likely_moves,
            "foul_trouble": foul_trouble}


MALONE_MOVES = {"season": "2024-25", "stoppages": 412, "moves": [
    {"label": "Call a timeout", "kind": "timeout", "probability": 0.21, "low": 0.17, "high": 0.26,
     "league": 0.15, "differs": True},
    {"label": "Take out Aaron Gordon", "kind": "substitution", "probability": 0.12, "low": 0.09, "high": 0.15,
     "league": 0.11, "differs": False},
    {"label": "Take out Russell Westbrook", "kind": "substitution", "probability": 0.004, "low": 0.003,
     "high": 0.006, "league": 0.004, "differs": False},
]}


DATA = {
    "seasons": "2021-22 to 2025-26", "games": 6150, "latest_game": "2026-04-12", "audited_coaches": 25,
    "close_game": {"max_margin": 5, "max_seconds_left": 360},
    "league_foul_trouble": {"Q1 2 fouls": 0.2, "Q3 4 fouls": 0.23, "Q4 5 fouls": 0.66},
    "coaches": [
        coach("Michael Malone", 1.53, {"close_games": 142, "q1_2_fouls": 0.08, "q3_4_fouls": 0.09, "q4_5_fouls": 0.86,
                                       "cost_per_starter_game": -0.00114, "low": -0.0015, "high": -0.0006,
                                       "season_wins": -0.47, "value_over_bench": 6.7, "cost_rank": 1},
              MALONE_MOVES),
        coach("Wes Unseld Jr.", 0.71, None),
        coach("Joe Mazzulla", 1.0, None, team="BOS", seasons="2022-23 to 2025-26", games=250),
    ],
    "current_coaches": {"BOS": "Joe Mazzulla"},
}


def run_page(html: str, hash_value: str = "", then: str = "console.log(nodes.card.textContent)") -> str:
    script = re.search(r"<script>(.*)</script>", html, re.S).group(1)
    result = subprocess.run(["node", "-e", FAKE_BROWSER + script + "\n" + then],
                            capture_output=True, text=True, check=True, env={**os.environ, "PAGE_HASH": hash_value})
    return result.stdout


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")


def test_missing_numbers_become_null_and_script_tags_cannot_break_out():
    data = {"coaches": [{"name": "</script><b>", "ratio": math.nan}]}
    html = render(data)
    assert "__SCOUT_DATA__" not in html
    assert "</script><b>" not in html
    assert without_missing(data)["coaches"][0]["ratio"] is None
    assert json.loads(json.dumps(without_missing(data), allow_nan=False))


@needs_node
def test_opens_on_the_coach_with_most_games_and_answers_both_questions():
    card = run_page(render(DATA))
    assert "Michael Malone" in card
    assert "Makes 53% more timeout calls than an average coach in the same situations." in card
    assert "His foul-trouble benching costs his team about 0.47 wins a season." in card
    # "Clearly different" follows the usual-habit range, not the wider one-season range.
    assert "Clearly more than average · the most of 3 coaches" in card  # timeouts
    assert "Not clearly different from average" in card  # substitutions: usual habit crosses average


@needs_node
def test_link_to_a_coach_and_missing_audit_message():
    card = run_page(render(DATA), "#Wes%20Unseld%20Jr.")
    assert "Makes 29% fewer timeout calls" in card
    assert "Not enough close games to audit" in card
    assert "Too few close finishes to rank his moves." in card


@needs_node
def test_likely_moves_lead_the_card_and_flag_only_coaches_who_differ():
    card = run_page(render(DATA))
    assert card.index("Most likely next moves") < card.index("Makes 53% more timeout calls")
    assert "within 5 points, last 6 minutes of the 4th" in card
    assert "Call a timeout" in card and "21%" in card and "Likely 17% to 26% · average coach 15%" in card
    assert card.count("often than the league") == 1  # only the timeout move, where his habit clearly differs
    assert "more often than the league" in card
    assert "Likely 0.3% to 0.6%" in card  # small chances keep a decimal instead of rounding to 0%
    assert "NaN" not in card


def test_close_game_uses_the_two_settings_and_each_coachs_latest_season(monkeypatch):
    rows = pd.DataFrame({
        "coach_name": ["A", "A", "A", "A", "A", "B"],
        "season": ["2025-26", "2025-26", "2025-26", "2025-26", "2024-25", "2024-25"],
        "is_fourth_or_overtime": [1, 1, 1, 1, 1, 1], "is_overtime": [0, 0, 0, 1, 0, 0],
        "period_seconds_left": [300, 400, 300, 100, 300, 300],
        "abs_score_margin": [5, 2, 6, 0, 1, 3],
    })
    # close; too early; too far apart; overtime; A's older season; B's latest season
    assert latest_close_game(rows).tolist() == [True, False, False, False, False, True]
    monkeypatch.setattr(scout_report, "CLOSE_GAME_MAX_MARGIN", 6)
    assert latest_close_game(rows).tolist()[2]


STANDOUT_DATA = {**DATA, "coaches": [*DATA["coaches"], coach("Former Coach", 2.4, None, team="CHI")],
                  "current_coaches": {"BOS": "Joe Mazzulla", "DEN": "Michael Malone", "WAS": "Wes Unseld Jr."}}


@needs_node
def test_standouts_show_the_clearest_habits_and_open_the_coach():
    output = run_page(render(STANDOUT_DATA), then="""
        const boxes = nodes["standout-grid"].children;
        console.log(boxes.map(box => box.textContent).join(" | "));
        console.log("HIDDEN " + nodes.standouts.hidden);
        boxes[1].listeners.click();
        console.log("OPENED " + nodes.card.textContent.slice(0, 20));""")
    shown, hidden, opened = output.strip().split("\n")
    assert shown.split(" | ") == [
        "Most timeouts +53% more timeouts than an average coach DEN Michael Malone Nuggets",
        "Fewest timeouts −29% fewer timeouts than an average coach WAS Wes Unseld Jr. Wizards",
        "Costliest foul habit −0.47 wins a season his foul-trouble benching costs "
        "DEN Michael Malone Nuggets"]
    # Mazzulla (exactly average) and substitutions (every range crosses average) have no standout,
    # and a former coach never does, however clear his habit.
    assert hidden == "HIDDEN false"
    assert opened.startswith("OPENED Wes Unseld Jr.")


@needs_node
def test_standouts_stay_hidden_when_no_current_coach_clearly_differs():
    output = run_page(render(DATA), then='console.log(nodes["standout-grid"].children.length, nodes.standouts.hidden)')
    assert output.strip() == "0 true"


@needs_node
def test_the_league_map_places_every_coach_and_rings_the_one_shown():
    output = run_page(render(STANDOUT_DATA), then="""
        const dots = nodes["map-frame"].children.filter(node => (node.getAttribute("class") || "").startsWith("map-dot"));
        const place = name => dots.find(dot => dot.getAttribute("data-coach") === name);
        const where = name => place(name).getAttribute("style").split(";").slice(0, 2).join(";");
        console.log(dots.length, nodes["league-map"].hidden);
        console.log(where("Joe Mazzulla") + " | " + where("Michael Malone") + " | " + where("Wes Unseld Jr."));
        console.log(place("Former Coach").getAttribute("class") + " | " + place("Michael Malone").getAttribute("class"));
        place("Joe Mazzulla").listeners.click();
        console.log(place("Joe Mazzulla").getAttribute("class") + " | " + place("Michael Malone").getAttribute("class") +
                    " | " + nodes["map-frame"].children.at(-1).textContent);""")
    count, places, kinds, after_click = output.strip().split("\n")
    assert count == "4 false"
    # Mazzulla's timeouts are exactly average (the middle across); every coach here makes 10% fewer
    # substitutions (below the middle). Malone calls more timeouts (right); Unseld fewer (left).
    mazzulla, malone, unseld = places.split(" | ")
    assert mazzulla.startswith("left:50%;") and float(mazzulla.split("top:")[1].rstrip("%")) > 50
    malone_x, malone_y = (float(part.split(":")[1].rstrip("%")) for part in malone.split(";"))
    unseld_x = float(unseld.split(";")[0].split(":")[1].rstrip("%"))
    assert malone_x > 50 and malone_y > 50 and unseld_x < 50
    assert kinds == "map-dot former | map-dot picked"  # Malone has the most games, so his card opens first
    assert after_click == "map-dot picked | map-dot | Joe Mazzulla"


@needs_node
def test_coaches_are_picked_by_team_with_former_coaches_kept_apart():
    picker = run_page(render(DATA), then='console.log(nodes["current-coaches"].textContent + " | " + '
                                         'nodes["former-coaches"].textContent)')
    current, former = picker.split(" | ")
    assert "Boston Celtics Joe Mazzulla · 250 games" in current
    assert "Malone" not in current
    assert "Denver Nuggets Michael Malone · last coached 2024-25" in former
    assert "Mazzulla" not in former


@needs_node
def test_clicking_a_team_box_opens_its_coach_and_marks_the_box():
    output = run_page(render(DATA), then='clickCoach("Joe Mazzulla"); console.log(nodes.card.textContent); '
                      'console.log(nodes["current-coaches"].children[0].getAttribute("aria-pressed"))')
    assert output.startswith("Joe Mazzulla")
    assert output.strip().endswith("true")


def test_current_coach_is_the_one_hired_last_in_the_latest_season(tmp_path):
    table = tmp_path / "head_coaches.csv"
    table.write_text("season,team,coach_name,from_date,note\n"
                     "2024-25,POR,Old Coach,2024-10-01,opening coach\n"
                     "2025-26,POR,Chauncey Billups,2025-10-01,opening coach\n"
                     "2025-26,POR,Tiago Splitter,2025-10-23,interim\n"
                     "2025-26,BOS,Joe Mazzulla,2025-10-01,opening coach\n")
    assert scout_report.current_coaches(table) == {"BOS": "Joe Mazzulla", "POR": "Tiago Splitter"}


def card_with_moves(*moves):
    """The page's card for one coach whose likely moves are (probability, league, differs)."""
    data = {**DATA, "coaches": [coach("Joe Mazzulla", 1.0, None, team="BOS", seasons="2025-26", likely_moves={
        "season": "2025-26", "stoppages": 300, "moves": [
            {"label": f"Move {index}", "kind": "timeout", "probability": probability, "low": probability - 0.02,
             "high": probability + 0.02, "league": league, "differs": differs}
            for index, (probability, league, differs) in enumerate(moves, start=1)]})]}
    return run_page(render(data))


@needs_node
def test_a_gap_under_2_points_reads_about_the_same_as_the_league():
    card = card_with_moves((0.090, 0.099, True))  # 0.9 points below the league
    assert "about the same as the league" in card
    assert "less often than the league" not in card


@needs_node
def test_a_gap_of_2_points_or_more_keeps_its_direction():
    card = card_with_moves((0.09, 0.15, True), (0.12, 0.10, True))  # 6 points below; exactly 2 above
    assert "less often than the league" in card
    assert "more often than the league" in card
    assert "about the same as the league" not in card


@needs_node
def test_moves_where_the_coach_does_not_clearly_differ_stay_untagged():
    card = card_with_moves((0.09, 0.15, False))
    assert "than the league" not in card and "as the league" not in card


@needs_node
def test_former_coaches_start_hidden_behind_a_heading_with_their_count():
    output = run_page(render(DATA), "#Joe%20Mazzulla",
                      then='console.log(nodes["former-summary"].textContent + " | " + Boolean(nodes["former-group"].open))')
    assert output.strip() == "Former coaches (2) | false"


@needs_node
def test_a_link_to_a_former_coach_opens_the_former_coaches_section():
    output = run_page(render(DATA), "#Michael%20Malone", then='console.log(Boolean(nodes["former-group"].open))')
    assert output.strip() == "true"


@needs_node
def test_report_opens_with_full_team_name_and_three_stat_tiles():
    card = run_page(render(DATA))
    assert card.startswith("Michael Malone Denver Nuggets 2021-22 to 2024-25 · 300 games")
    assert "Timeouts +53% more timeouts than an average coach A real habit" in card
    assert "Substitutions −10% fewer player swaps than an average coach Could be chance" in card
    assert ("Foul trouble −0.47 wins in an 82-game season, from resting players near the 6-foul limit "
            "A real effect") in card


@needs_node
def test_tiles_use_words_a_non_fan_already_knows():
    # Derek's done line (2026-11-30): someone who does not follow basketball reads the three
    # tiles and says what each means and whether it is a real habit or could be chance.
    tiles = run_page(render(DATA)).split("Most likely next moves")[0]
    for jargon in ["Subs ", "subs ", "foul trouble A", "benching", "normal range", "usual habit"]:
        assert jargon not in tiles
    assert tiles.count("Could be chance") + tiles.count("A real") == 3
    unmeasured = run_page(render(DATA), "#Wes%20Unseld%20Jr.").split("Most likely next moves")[0]
    assert "not enough close games to measure Not measured" in unmeasured and "audit" not in unmeasured.lower()


@needs_node
def test_tiles_say_they_describe_habits_not_how_good_he_is():
    # Derek (2026-12-02): the tiles put a named coach next to numbers that read like a
    # verdict on his job. A line right under them says what they measure, and that foul
    # trouble is the one score that judges a choice, against a model with limits.
    tiles = run_page(render(DATA)).split("Most likely next moves")[0]
    assert "not whether it's right or whether he's a good coach" in tiles
    assert "Foul trouble is the one score that judges a choice" in tiles
    assert tiles.index("A real effect") < tiles.index("not whether it's right")


@needs_node
def test_moves_show_this_coach_next_to_an_average_coach():
    card = run_page(render(DATA))
    assert "This coach" in card and "Average coach" in card


@needs_node
def test_moves_card_explains_its_ranges_in_plain_words_where_the_reader_is():
    # A non-fan reading the first card should not hit "stoppage" or "95%" and have to scroll to
    # "How to read this" at the bottom: the spread is explained in a line on the card, not a fold.
    moves = run_page(render(DATA)).split("Most likely next moves")[1].split("Timeouts")[0]
    assert "stoppage" not in moves.lower() and "95%" not in moves and "Range " not in moves
    assert "Likely 17% to 26% · average coach 15%" in moves
    assert "His true chance is almost certainly inside the likely spread" in moves
    assert "What do the ranges mean?" not in moves
    empty = run_page(render(DATA), "#Wes%20Unseld%20Jr.")
    assert "Too few close finishes to rank his moves." in empty and "stoppage" not in empty.lower()


@needs_node
def test_picking_a_team_shrinks_the_grid_to_a_strip_and_show_all_brings_it_back():
    output = run_page(render(DATA), then='console.log(nodes.picker.getAttribute("class")); clickCoach("Joe Mazzulla"); '
                      'console.log(nodes.picker.getAttribute("class")); nodes["show-all"].listeners.click(); '
                      'console.log(nodes.picker.getAttribute("class"))')
    assert output.split("\n")[:3] == ["picker", "picker compact", "picker"]


@needs_node
@pytest.mark.parametrize("link", ["#Joe%20Mazzulla", "#Wes%20Unseld%20Jr."])  # a current and a former coach
def test_a_shared_link_scrolls_to_the_card_and_shrinks_the_grid_like_a_tap(link):
    output = run_page(render(DATA), link, then='console.log(scrolledTo.includes(nodes.card)); '
                      'console.log(nodes.picker.getAttribute("class"))')
    assert output.split("\n")[:2] == ["true", "picker compact"]


@needs_node
def test_opening_the_page_without_a_link_stays_on_the_full_grid():
    output = run_page(render(DATA), then='console.log(scrolledTo.length); console.log(nodes.picker.getAttribute("class"))')
    assert output.split("\n")[:2] == ["0", "picker"]


@needs_node
def test_where_he_stands_shows_one_dot_per_coach_and_labels_his_own():
    card = run_page(render(DATA))
    assert "Where he stands: each dot is one of 3 coaches" in card
    assert "Michael Malone +53%" in card
    output = run_page(render(DATA), then="""
        const all = node => [node, ...node.children.flatMap(all)];
        const strips = all(nodes.card).filter(node => node.getAttribute && node.getAttribute("class") === "field-strip");
        console.log(strips.length, strips.map(strip => strip.children.filter(dot => dot.getAttribute("class") === "other").length).join(","),
                    strips[0].getAttribute("aria-label"))""")
    assert output.strip() == ("2 3,3 Michael Malone makes 53% more timeout calls than average, the most of 3 coaches")


def test_a_situation_sets_the_score_clock_and_usable_timeouts():
    from coachmodel.scout_report import with_situation
    rows = pd.DataFrame({"score_margin": [4, -2], "abs_score_margin": [4, 2], "period_seconds_left": [300.0, 200.0],
                         "game_seconds_elapsed": [2580.0, 2680.0], "is_last_two_minutes": [False, False],
                         "is_late_and_close": [False, False], "timeouts_remaining": [4, 1], "has_ball": [True, False]})
    late = with_situation(rows, -3, 60)
    assert late["score_margin"].tolist() == [-3, -3] and late["abs_score_margin"].tolist() == [3, 3]
    assert late["game_seconds_elapsed"].tolist() == [2820, 2820]
    assert late["is_last_two_minutes"].all() and late["is_late_and_close"].all()
    assert late["timeouts_remaining"].tolist() == [2, 1]  # no more than 2 usable after 2:59
    assert late["has_ball"].tolist() == [True, False]  # everything else as it was
    early = with_situation(rows, 8, 360)
    assert not early["is_late_and_close"].any() and early["timeouts_remaining"].tolist() == [4, 1]


SITUATION_DATA = {**DATA, "situations": {"margins": [-3, 0], "seconds": [360, 60]}, "coaches": [
    {**DATA["coaches"][0], "likely_moves": {**MALONE_MOVES, "moves": [
        {**MALONE_MOVES["moves"][0], "what_if": [[40, 25, 30, 52], [300, 180, 250, 350], [38, 24, 29, 50], [280, 170, 230, 330]]},
        {**MALONE_MOVES["moves"][1], "what_if": [[120, 110, 90, 150]] * 4},
        {**MALONE_MOVES["moves"][2], "what_if": [[4, 4, 3, 6]] * 4},
    ]}},
    *DATA["coaches"][1:]]}

PICK_SITUATION = """
const everything = [];
(function walk(node) { everything.push(node); (node.children || []).forEach(walk); })(nodes.card);
const [score, clock] = everything.filter(node => node.tag === "select");
const back = everything.find(node => node.tag === "button" && node.textContent.includes("Back to his real games"));
function names(node = nodes.card, found = []) {  // move names in the order shown
  if (node.getAttribute("class") === "name") found.push(node.textContent);
  node.children.forEach(child => names(child, found));
  return found;
}
"""


@needs_node
def test_picking_a_situation_updates_and_reranks_his_moves():
    output = run_page(render(SITUATION_DATA), then=PICK_SITUATION + """
        score.value = "0"; clock.value = "1"; score.listeners.change();   // down 3, 1:00 left
        console.log(nodes.card.textContent);
        console.log("ORDER " + names().join(" | "));
        clock.value = "0"; clock.listeners.change();                       // down 3, 6:00 left
        console.log("ORDER " + names().join(" | "));
        back.listeners.click();
        console.log("BACK " + nodes.card.textContent);
    """)
    late_order, early_order, back = [line for line in output.splitlines() if line.startswith(("ORDER", "BACK"))]
    assert "If play stops with his team down 3 and 1:00 left in the 4th quarter" in output
    assert "30%" in output and "Likely 25% to 35% · average coach 18%" in output
    assert late_order == "ORDER Call a timeout | Take out Aaron Gordon | Take out Russell Westbrook"
    assert early_order == "ORDER Take out Aaron Gordon | Call a timeout | Take out Russell Westbrook"  # 12% beats 4%
    assert "The next time play stops in a close game" in back and "If play stops" not in back


@needs_node
def test_moves_without_a_what_if_grid_show_no_controls():
    card = run_page(render(DATA))
    assert "What if his team is" not in card
    assert "What if his team is" in run_page(render(SITUATION_DATA))


MATCHUP_DATA = {**DATA, "game_prediction": {
    "season": "2025-26", "home_edge": 0.25, "slope": 0.13, "ratings": {"BOS": 7.0, "WAS": -11.0, "DEN": 0.0},
    "test_season_games": 1230, "test_accuracy": 0.69,
    "calibration": [{"low": 0.5, "high": 0.55, "games": 219, "favorite_won": 0.57},
                    {"low": 0.9, "high": 1.0, "games": 22, "favorite_won": 0.82}]}}

PICK_TEAMS = """
const [title, line, slots, chooser, result] = nodes.matchup.children;
const choice = team => chooser.children[1].children.find(button => button.getAttribute("data-team") === team);
const swap = slots.children[1];
"""


@needs_node
def test_picking_two_teams_shows_each_chance_and_the_track_record():
    # Derek (2026-12-06): pick two teams in two taps and see who's favored at once, no dropdowns.
    # Boston at home to Washington: gap 18 points, log-odds 0.25 + 0.13 x 18 = 2.59, so 93%.
    output = run_page(render(MATCHUP_DATA), then=PICK_TEAMS + """
        console.log("NONE " + nodes.matchup.textContent);
        choice("BOS").listeners.click();
        console.log("ONE " + nodes.matchup.textContent + " | WAS-BOS-OFF " + choice("BOS").getAttribute("disabled"));
        choice("WAS").listeners.click();
        console.log("TWO " + nodes.matchup.textContent + " | CHOOSER-HIDDEN " + chooser.hidden);
        swap.listeners.click();
        console.log("SWAP " + nodes.matchup.textContent);
    """)
    none, one, two, swapped = (next(line for line in output.splitlines() if line.startswith(tag))
                               for tag in ("NONE", "ONE", "TWO", "SWAP"))
    assert "Pick the home team" in none and "Pick both teams to see who's favored." in none and "%" not in none
    assert "Pick the visiting team" in one and "%" not in one and "WAS-BOS-OFF " in one and "WAS-BOS-OFF null" not in one
    assert "93% Boston Celtics (at home)" in two and "7% Washington Wizards (away)" in two
    assert "Boston Celtics favored." in two and "CHOOSER-HIDDEN true" in two
    assert "favorites given 90% to 100% won 82% of 22 games" in two
    assert "11% Washington Wizards (at home)" in swapped and "89% Boston Celtics (away)" in swapped


@needs_node
def test_the_benches_put_both_coaches_side_by_side_and_open_their_cards():
    # Classmate feedback: compare two coaches head to head. Denver at home to Boston.
    data = {**MATCHUP_DATA, "current_coaches": {"BOS": "Joe Mazzulla", "DEN": "Michael Malone"}}
    output = run_page(render(data), then=PICK_TEAMS + """
        choice("DEN").listeners.click();
        choice("BOS").listeners.click();
        const tape = result.children[result.children.length - 1];
        console.log("TAPE " + tape.textContent);
        console.log("BOLD " + tape.children.slice(2, 5).map(row =>
            row.children.filter(cell => cell.getAttribute("class") === "tape-value clear").map(cell => cell.textContent).join(",")).join(" / "));
        tape.children[1].children[0].children[1].listeners.click();
        console.log("OPENED " + nodes.card.textContent.slice(0, 20));
        slots.children[2].listeners.click();
        choice("WAS").listeners.click();
        console.log("NOBODY " + result.children[result.children.length - 1].textContent);
    """)
    tape, bold, opened, nobody = (next(line for line in output.splitlines() if line.startswith(tag))
                                  for tag in ("TAPE", "BOLD", "OPENED", "NOBODY"))
    assert "The benches DEN Michael Malone vs BOS Joe Mazzulla" in tape
    assert "+53% Timeouts +0%" in tape and "−10% Substitutions −10%" in tape and "−0.47 wins Foul trouble –" in tape
    assert bold == "BOLD +53% /  / −0.47 wins"  # only Malone's real habits are bold
    assert opened.startswith("OPENED Michael Malone")
    assert "BOS Joe Mazzulla" not in nobody and "No coach data" in nobody  # Washington has no coach in the data



@needs_node
def test_a_new_coach_is_named_on_the_benches_with_why_he_has_no_numbers():
    # Washington's interim coach (2026-27) has too few games for a card: name him, say why.
    data = {**MATCHUP_DATA, "min_games": 40,
            "current_coaches": {"BOS": "Joe Mazzulla", "WAS": "Adam Caporn"}}
    output = run_page(render(data), then=PICK_TEAMS + """
        choice("BOS").listeners.click();
        choice("WAS").listeners.click();
        console.log("TAPE " + result.children[result.children.length - 1].textContent);
    """)
    tape = " ".join(next(line for line in output.splitlines() if line.startswith("TAPE")).split())
    assert "BOS Joe Mazzulla vs WAS Adam Caporn" in tape and "No coach data" not in tape
    assert "Adam Caporn has fewer than 40 games so far, too few to compare yet." in tape

ABSENCE_DATA = {**MATCHUP_DATA, "game_prediction": {
    **MATCHUP_DATA["game_prediction"], "test_season": "2025-26", "season": "2026-27",
    "missing_weights": {"value": -0.02, "minutes": -0.26},
    "missing": {"BOS": {"value": 3.0, "minutes": 0.75, "players": [{"name": "Jayson Tatum", "minutes": 36},
                                                                    {"name": "Deep Bench", "minutes": 4}]}}}}


@needs_node
def test_who_missed_the_last_game_shifts_the_chance_and_is_named():
    # Derek's done line (2026-12-08): pick two teams, see which rotation players missed each
    # team's last game, and watch the chances shift. Boston at home to Washington, Boston
    # missing 3.0 value-minutes and 0.75 of a game's minutes: 2.59 - 0.06 - 0.195 = 2.335, 91%
    # (93% with everyone back). Players under 10 usual minutes are counted, not named.
    output = run_page(render(ABSENCE_DATA), then=PICK_TEAMS + """
        choice("BOS").listeners.click();
        choice("WAS").listeners.click();
        console.log("TWO " + nodes.matchup.textContent);
    """)
    two = " ".join(next(line for line in output.splitlines() if line.startswith("TWO")).split())
    assert "91% Boston Celtics (at home)" in two and "9% Washington Wizards (away)" in two
    assert "Celtics missed in their last game: Jayson Tatum (36 min)." in two and "Deep Bench" not in two
    assert "Wizards had their regular rotation in their last game." in two
    assert "With everyone back: Boston Celtics 93%." in two
    assert "Track record: in 2025-26" in two     # the held-out season, not the current one


@needs_node
def test_no_ratings_means_no_matchup_card():
    assert run_page(render(DATA), then="console.log(nodes.matchup.children.length)").strip() == "0"


def fitted_with_season_effects(season_effects: dict[str, float], stoppages: dict[str, int]):
    """A stand-in for fit_on_all_games: one coach on one team, every stoppage at a 10% base
    chance, his usual effect 0 and the given departure in each season."""
    seasons = [season for season, count in stoppages.items() for _ in range(count)]
    rows = pd.DataFrame({"coach_name": "Joe Mazzulla", "stint": "Joe Mazzulla (BOS)", "season": seasons})
    rows["coach_season"] = rows["coach_name"] + " " + rows["season"]
    model = GroupEffects(rows, {level: LEVEL_COLUMNS[level] for level in ("coach", "stint", "season")})
    model.effects = {"coach": {"Joe Mazzulla": 0.0}, "stint": {"Joe Mazzulla (BOS)": 0.0},
                     "season": {f"Joe Mazzulla {season}": effect for season, effect in season_effects.items()}}
    return model, rows, np.full(len(rows), logit(0.1))


def test_each_season_compares_his_calls_with_an_average_coach_and_drops_thin_seasons():
    fitted = fitted_with_season_effects({"2022-23": -0.3, "2025-26": 0.3, "2023-24": 0.0},
                                        {"2022-23": 10000, "2025-26": 10000, "2023-24": 500})
    seasons = seasons_for_page(habit_seasons(fitted, "timeout"))["Joe Mazzulla"]
    assert [season["season"] for season in seasons] == ["2022-23", "2025-26"]
    early, late = seasons
    assert early["ratio"] == pytest.approx(expit(logit(0.1) - 0.3) / 0.1)
    assert early["low"] < early["ratio"] < early["high"] < late["low"] < late["ratio"] < late["high"]


@needs_node
def test_timeouts_show_each_season_with_its_value_and_range():
    # Derek's done line (2026-12-05): pick Mazzulla, see his timeout habit for each season
    # with ranges, and tell 2022-23 apart from 2025-26 in a few seconds.
    mazzulla = {**coach("Joe Mazzulla", 0.75, None, team="BOS", seasons="2022-23 to 2025-26", games=250),
                "timeout_seasons": [{"season": "2022-23", "ratio": 0.55, "low": 0.50, "high": 0.61},
                                    {"season": "2025-26", "ratio": 0.88, "low": 0.80, "high": 0.97}]}
    data = {**DATA, "coaches": [mazzulla, coach("Wes Unseld Jr.", 0.71, None)]}
    timeouts = run_page(render(data), "#Joe%20Mazzulla").split("Timeouts")[-1].split("Substitutions")[0]
    assert "Season by season" in timeouts
    assert "2022-23 -45% (-50% to -39%)" in timeouts and "2025-26 -12% (-20% to -3%)" in timeouts
    assert "don't overlap" in timeouts
    assert "Season by season" not in run_page(render(data), "#Wes%20Unseld%20Jr.")


@needs_node
def test_substitutions_show_each_season_too():
    brown = {**coach("Mike Brown", 1.0, None, team="NYK", seasons="2021-22 to 2025-26", games=300),
             "substitution_seasons": [{"season": "2024-25", "ratio": 1.10, "low": 1.02, "high": 1.19},
                                      {"season": "2025-26", "ratio": 1.40, "low": 1.30, "high": 1.51}]}
    page = run_page(render({**DATA, "coaches": [brown, coach("Wes Unseld Jr.", 0.71, None)]}), "#Mike%20Brown")
    substitutions = page.split("Substitutions")[-1]
    assert "Season by season" in substitutions
    assert "2024-25 +10% (+2% to +19%)" in substitutions and "2025-26 +40% (+30% to +51%)" in substitutions
    assert "Season by season" not in page.split("Substitutions")[-2]  # no timeout seasons given


@needs_node
def test_the_page_says_how_current_its_data_is_and_never_calls_itself_today():
    # Derek, 2026-12-07: "Today's standouts" listed coaches whose teams had not played; the data
    # ended at the 2025-26 regular season, so the page must say where it stops.
    page = render(DATA)
    assert "Today's standouts" not in page and "Standout habits" in page
    assert run_page(page, then='console.log(nodes["data-line"].textContent)').strip().endswith(
        "6,150 games, through April 12, 2026.")


def test_a_night_highlights_only_what_survives_many_comparisons():
    from coachmodel.scout_report import benjamini_hochberg, two_sided

    # 60 counts a night: one far off, the rest the kind chance gives.
    p_values = [0.0001] + [0.03, 0.04] + [0.5] * 57
    assert benjamini_hochberg(p_values, 0.10) == [True] + [False] * 59
    assert benjamini_hochberg([0.001, 0.002, 0.003], 0.10) == [True, True, True]
    # One timeout where an average coach calls about 9 in 140 chances is far off; 4 is not.
    chances = np.full(140, 9 / 140)
    assert two_sided(1, chances) < 0.01 and two_sided(9, chances) > 0.5


def night_side(team, coach, timeouts, average, clear=False):
    return {"team": team, "coach": coach,
            "timeout": {"made": timeouts, "average": average, "usual": average, "p_value": 0.001 if clear else 0.6, "clear": clear},
            "substitution": {"made": 30, "average": 31.0, "usual": 31.0, "p_value": 0.8, "clear": False}}


NIGHT = {"date": "2026-12-06", "false_discovery_rate": 0.1, "games": [
    {"game_id": "1", "home_points": 112, "away_points": 108,
     "home": night_side("BOS", "Joe Mazzulla", 5, 4.9), "away": night_side("CHI", "Billy Donovan", 5, 4.6)},
    {"game_id": "2", "home_points": 99, "away_points": 120,
     "home": night_side("DEN", "Michael Malone", 1, 8.8, clear=True), "away": night_side("WAS", None, 3, 3.0)},
]}


@needs_node
def test_last_night_shows_each_game_with_the_far_off_counts_first_and_opens_the_coach():
    # Derek, 2026-12-07: the top of the page should be about last night's games, not habits.
    output = run_page(render({**DATA, "last_night": NIGHT}), then="""
        const list = nodes["night-list"];
        console.log("HEAD " + nodes["last-night-title"].textContent + " / " + nodes["last-night"].hidden);
        console.log("FIRST " + list.children[0].textContent);
        console.log("REST " + list.children[1].textContent);
        list.children[0].children[0].children[1].children[2].listeners.click();
        console.log("OPENED " + nodes.card.textContent.slice(0, 20));
    """)
    head, first, rest, opened = (next(line for line in output.splitlines() if line.startswith(tag))
                                 for tag in ("HEAD", "FIRST", "REST", "OPENED"))
    assert "/ false" in head and ("Latest games" in head or "Last night" in head)
    assert "WAS120at99DEN" in first.replace(" ", "")
    assert "1avg8.8farfewertimeoutsthananaveragecoach" in first.replace(" ", "")
    assert "No coach data" in first
    assert "The other 1 games" in rest and "Joe Mazzulla" in rest
    assert opened.startswith("OPENED Michael Malone")


@needs_node
def test_the_night_heading_never_claims_to_be_newer_than_the_data():
    output = run_page(render({**DATA, "last_night": NIGHT}), then="""
        console.log([nightHeading("2026-12-06", new Date(2026, 11, 7, 9)), nightHeading("2026-12-07", new Date(2026, 11, 7, 23)),
                     nightHeading("2026-04-12", new Date(2026, 11, 7))].join(" | "));
    """)
    assert output.strip().splitlines()[-1] == "Last night | Today's games | Latest games: April 12, 2026"


@needs_node
def test_no_night_data_keeps_the_section_hidden():
    assert run_page(render(DATA), then='console.log(nodes["last-night"].hidden)').strip().splitlines()[-1] == "true"
