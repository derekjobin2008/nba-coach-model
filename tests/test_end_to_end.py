"""End to end: saved play-by-play -> SQL pipeline -> model fits -> page -> a click in Chrome.

Every other test checks one piece with stand-ins around it. This one runs the whole path a
visitor depends on with nothing faked in between, on the three fixture games, and checks that
the card shows what the models computed. It catches one step handing the next stale, renamed
or flipped data; it cannot say whether the model is right (the held-out checks do that) or
whether people understand the page (a classmate does that).

With three games the fits are weak but fast, and no coach has enough close games for the
foul-trouble audit or the likely-moves card, so the page's "not enough" states are checked too.
Writing this test found three bugs that full data had hidden: a team seen only on the road had
no name (the model fit crashed), the audit crashed instead of auditing nobody, and the page
builder read player names from wherever it was run.
"""

import math
from pathlib import Path

import pytest
from chrome import PHONE, in_chrome, needs_chrome, open_page

from coachmodel import scout_report

FIXTURES = Path(__file__).parent / "fixtures" / "data"
pytestmark = needs_chrome


@pytest.fixture(scope="module")
def built_page(database, tmp_path_factory):
    data = scout_report.compute(database, min_games=1, players_path=FIXTURES / "raw" / "players.json")
    data["current_coaches"] = scout_report.current_coaches(FIXTURES / "head_coaches.csv")
    path = tmp_path_factory.mktemp("end_to_end") / "index.html"
    path.write_text(scout_report.render(data))
    return path.as_uri(), data


def more_or_fewer(ratio: float, noun: str) -> str:
    """The card's headline, written independently of the page's JavaScript."""
    change = round(abs(ratio - 1) * 100)
    if change == 0:
        return f"Makes about as many {noun} as an average coach in the same situations."
    return f"Makes {change}% {'more' if ratio > 1 else 'fewer'} {noun} than an average coach in the same situations."


def test_the_pipeline_puts_the_fixture_coaches_on_the_page(built_page):
    _, data = built_page
    # The regular-season fixture games (2024-25): Pacers at Knicks, Pacers at Cavaliers, and
    # Nets at Raptors (where a team uses all four 4th-quarter timeouts).
    assert sorted(coach["name"] for coach in data["coaches"]) == [
        "Darko Rajakovic", "Jordi Fernandez", "Kenny Atkinson", "Rick Carlisle", "Tom Thibodeau"]
    assert data["games"] == 3
    for coach in data["coaches"]:
        assert 0 < coach["timeouts"]["low"] < coach["timeouts"]["ratio"] < coach["timeouts"]["high"]
        assert 0 < coach["substitutions"]["low"] < coach["substitutions"]["ratio"] < coach["substitutions"]["high"]


def test_clicking_each_team_shows_the_numbers_the_models_computed(built_page, database, tmp_path):
    url, data = built_page
    # The models' own numbers, fit again here, so a mix-up anywhere in the page builder shows.
    model_ratio = {task: scout_report.task_summary(database, task)[0]["ratio"] for task in ("timeout", "substitution")}
    runs = [open_page(url, PHONE)]
    for coach in data["coaches"]:
        runs.append({"run": f"""
            document.querySelector('.coach-box[data-coach="{coach['name']}"]').click();
            const text = id => document.getElementById(id)?.querySelector('.headline')?.textContent;
            return {{name: document.querySelector('.coach-head h2').textContent,
                    timeouts: text('timeouts-detail'), substitutions: text('substitutions-detail'),
                    card: document.getElementById('card').textContent,
                    moves: [...document.querySelectorAll('.move .name')].map(name => name.textContent)}};"""})
    shown = in_chrome(runs, tmp_path)
    for coach, card in zip(data["coaches"], shown):
        assert card["name"] == coach["name"]
        assert card["timeouts"] == more_or_fewer(model_ratio["timeout"][coach["name"]], "timeout calls")
        assert card["substitutions"] == more_or_fewer(model_ratio["substitution"][coach["name"]], "substitutions")
        # The double-overtime game is close at the end; the blowout is not. Each card shows
        # his ranked moves when the model has them and says so when it does not.
        model_moves = [move["label"] for move in (coach["likely_moves"] or {}).get("moves", [])]
        if model_moves:
            assert card["moves"] == model_moves
        else:
            assert "Too few close finishes to rank his moves." in card["card"]
        # Too little data for the audit (it needs 100 close games): the page says so instead of breaking.
        assert "Not enough close games to audit his foul-trouble decisions" in card["card"]
    assert any(coach["likely_moves"] and coach["likely_moves"]["moves"] for coach in data["coaches"])
    assert not all(coach["likely_moves"] and coach["likely_moves"]["moves"] for coach in data["coaches"])


def test_picking_a_situation_shows_the_models_what_if_numbers(built_page, tmp_path):
    # The what-if grid comes from re-scoring each coach's real close-game stoppages with
    # the chosen score and clock; the page must show exactly the grid's number.
    url, data = built_page
    situations = data["situations"]
    margin, seconds = situations["margins"].index(-3), situations["seconds"].index(60)
    coach = next(coach for coach in data["coaches"] if coach["likely_moves"] and coach["likely_moves"]["moves"])
    cell = margin * len(situations["seconds"]) + seconds
    top = max(coach["likely_moves"]["moves"], key=lambda move: move["what_if"][cell][0])
    [shown] = in_chrome([open_page(url, PHONE), {"run": f"""
        document.querySelector('.coach-box[data-coach="{coach['name']}"]').click();
        const [score, clock] = document.querySelectorAll('.what-if select');
        score.value = "{margin}"; score.dispatchEvent(new Event("change"));
        clock.value = "{seconds}"; clock.dispatchEvent(new Event("change"));
        const first = document.querySelector('.move');
        return {{intro: document.querySelector('.what-if').previousElementSibling.textContent,
                name: first.querySelector('.name').textContent, chance: first.querySelector('.chance').textContent,
                back: !document.querySelector('.back-to-real').hidden,
                fits: document.documentElement.scrollWidth <= innerWidth}};"""}], tmp_path)
    value = top["what_if"][cell][0] / 10
    assert shown["intro"].startswith("If play stops with his team down 3 and 1:00 left")
    assert shown["name"] == top["label"]
    # The page rounds halves up (JavaScript's Math.round); Python's round() would not.
    assert shown["chance"] == (f"{value:.1f}%" if value < 1 else f"{math.floor(value + 0.5)}%")
    assert shown["back"] and shown["fits"]


def test_the_who_would_win_card_shows_the_models_chances(built_page, tmp_path):
    # The fixture seasons have no held-out games, so the card says it has no track record
    # yet instead of breaking; the chances still follow the fitted ratings.
    url, data = built_page
    prediction = data["game_prediction"]
    home, away = sorted(prediction["ratings"])[:2]
    gap = prediction["ratings"][home] - prediction["ratings"][away]
    expected = 1 / (1 + math.exp(-(prediction["home_edge"] + prediction["slope"] * gap)))
    [shown] = in_chrome([open_page(url, PHONE), {"run": f"""
        document.querySelector('#matchup .team-choice[data-team="{home}"]').click();
        document.querySelector('#matchup .team-choice[data-team="{away}"]').click();
        return {{chances: [...document.querySelectorAll('#matchup .chance')].map(node => node.textContent),
                text: document.getElementById('matchup').textContent,
                fits: document.documentElement.scrollWidth <= innerWidth}};"""}], tmp_path)
    home_percent = math.floor(expected * 100 + 0.5)  # JavaScript's Math.round; the two add to 100
    assert shown["chances"] == [f"{home_percent}%", f"{100 - home_percent}%"]
    assert "No held-out season to check calls like this against yet." in shown["text"]
    assert shown["fits"]
