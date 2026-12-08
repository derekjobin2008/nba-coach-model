"""The scout page in a real (headless) Chrome, at phone and laptop widths, in both themes.

The other page tests run the page's JavaScript against a small fake browser, which cannot see
layout, styles or scrolling. These are regression tests for bugs only a real browser showed:
the picked team box not highlighted, the page scrolling sideways (or, now, a line cut off) on a phone, a shared link
leaving the card below the team grid, and a picked former coach missing from the pinned strip.
They use the page's real data (taken from docs/index.html) with the current template, and skip
when Chrome or Node.js is not installed.
"""

import json
import re
from pathlib import Path

import pytest
from chrome import LAPTOP, PHONE, in_chrome, needs_chrome, open_page

from coachmodel.scout_report import render

ROOT = Path(__file__).resolve().parents[1]
pytestmark = needs_chrome


@pytest.fixture(scope="module")
def page_url(tmp_path_factory):
    """The current template filled with the published page's data, saved as a local file."""
    published = (ROOT / "docs" / "index.html").read_text()
    data = json.loads(re.search(r"^const DATA = (.*);$", published, re.M).group(1))
    path = tmp_path_factory.mktemp("page") / "index.html"
    path.write_text(render(data))
    return path.as_uri(), data


SHOWN = "const shown = node => { const box = node.getBoundingClientRect(); return box.width > 0 && box.height > 0; };"
PICKED = "[...document.querySelectorAll('.coach-box')].filter(box => box.getAttribute('aria-pressed') === 'true')"


@pytest.mark.parametrize("dark,motion", [(False, False), (True, False), (False, True)], ids=["light", "dark", "animated"])
def test_no_coach_scrolls_sideways_or_gets_cut_off_on_a_phone(page_url, tmp_path, dark, motion):
    url, data = page_url
    # Click through every coach. A line too wide for a phone either makes the page scroll
    # sideways or, since the card hides what overflows it, gets cut off at the card's edge.
    [problems] = in_chrome([open_page(url, PHONE, dark, motion=motion), {"run": """
        const problems = [];
        for (const box of document.querySelectorAll('.coach-box')) {
          box.click();
          await new Promise(resolve => setTimeout(resolve, 20));
          if (document.documentElement.scrollWidth > innerWidth) problems.push(`${box.dataset.coach}: page scrolls sideways`);
          const card = document.getElementById('card').getBoundingClientRect();
          for (const node of document.querySelectorAll('#card *')) {
            const edge = node.getBoundingClientRect();
            if (edge.width && (edge.right > card.right + 1 || edge.left < card.left - 1)) {
              problems.push(`${box.dataset.coach}: cut off: ${node.className || node.tagName} "${node.textContent.slice(0, 40)}"`);
              break;
            }
          }
          // Text that does not wrap can spill out of a box that fits, so measure the words too.
          const walker = document.createTreeWalker(document.getElementById('card'), NodeFilter.SHOW_TEXT);
          const range = document.createRange();
          while (walker.nextNode()) {
            range.selectNodeContents(walker.currentNode);
            const words = range.getBoundingClientRect();
            if (words.width && (words.right > card.right + 1 || words.left < card.left - 1)) {
              problems.push(`${box.dataset.coach}: text cut off: "${walker.currentNode.textContent.slice(0, 40)}"`);
              break;
            }
          }
        }
        return [document.querySelectorAll('.coach-box').length, problems];"""}], tmp_path)
    assert problems == [len(data["coaches"]), []]


def test_clicking_a_team_box_highlights_that_box_only(page_url, tmp_path):
    url, data = page_url
    team = sorted(data["current_coaches"])[3]
    name = data["current_coaches"][team]
    [picked] = in_chrome([open_page(url, LAPTOP), {"run": f"""
        document.querySelector('.coach-box[data-coach="{name}"]').click();
        const picked = {PICKED};
        return [picked.map(box => box.dataset.coach), getComputedStyle(picked[0]).borderTopWidth,
                document.querySelector('.coach-head h2').textContent];"""}], tmp_path)
    assert picked == [[name], "2px", name]


@pytest.mark.parametrize("dark", [False, True], ids=["light", "dark"])
def test_a_shared_link_lands_on_the_card_with_the_strip_pinned_above(page_url, tmp_path, dark):
    url, data = page_url
    name = data["current_coaches"]["CHI"]
    [landed] = in_chrome([open_page(url, PHONE, dark, link=name.replace(" ", "%20")), {"run": f"""
        {SHOWN}
        await new Promise(resolve => setTimeout(resolve, 700));
        const picker = document.getElementById('picker').getBoundingClientRect();
        const card = document.getElementById('card').getBoundingClientRect();
        const picked = {PICKED};
        return {{picker: document.getElementById('picker').className, pickerTop: picker.top,
                cardOnScreen: card.top >= picker.bottom - 1 && card.top < innerHeight / 2,
                picked: picked.map(box => box.dataset.coach), pickedShown: picked.every(shown)}};"""}], tmp_path)
    assert landed == {"picker": "picker compact", "pickerTop": 0, "cardOnScreen": True,
                      "picked": [name], "pickedShown": True}


def test_a_picked_former_coach_shows_in_the_strip_and_nowhere_else(page_url, tmp_path):
    url, data = page_url
    current = set(data["current_coaches"].values())
    former = next(coach["name"] for coach in data["coaches"] if coach["name"] not in current)
    strip = f"""
        {SHOWN}
        await new Promise(resolve => setTimeout(resolve, 100));
        return {{former: [...document.querySelectorAll('#former-coaches .coach-box')].filter(shown).map(box => box.dataset.coach),
                heading: shown(document.getElementById('former-summary'))}};"""
    [former_picked, current_picked, all_shown] = in_chrome([
        open_page(url, PHONE, link=former.replace(" ", "%20")), {"run": strip},
        open_page(url, PHONE, link=data["current_coaches"]["CHI"].replace(" ", "%20")), {"run": strip},
        {"run": "document.getElementById('show-all').click();" + strip},
    ], tmp_path)
    assert former_picked == {"former": [former], "heading": False}
    assert current_picked == {"former": [], "heading": False}
    assert all_shown["heading"] is True  # "Show all" brings back the former coaches' heading


def test_changing_the_coach_in_the_address_bar_switches_the_card(page_url, tmp_path):
    url, data = page_url
    current = set(data["current_coaches"].values())
    former = next(coach["name"] for coach in data["coaches"] if coach["name"] not in current)
    [switched] = in_chrome([open_page(url, PHONE, link=data["current_coaches"]["CHI"].replace(" ", "%20")), {"run": f"""
        location.hash = {json.dumps("#" + former.replace(" ", "%20"))};
        await new Promise(resolve => setTimeout(resolve, 300));
        return [document.querySelector('.coach-head h2').textContent,
                {PICKED}.map(box => box.dataset.coach), document.getElementById('picker').className];"""}], tmp_path)
    assert switched == [former, [former], "picker compact"]


@pytest.mark.parametrize("section", ["timeouts-detail", "substitutions-detail"])
def test_every_coach_shows_as_a_visible_dot_in_the_where_he_stands_chart(page_url, tmp_path, section):
    url, data = page_url
    [chart] = in_chrome([open_page(url, PHONE), {"run": f"""
        const dots = [...document.querySelectorAll('#{section} .field-strip .other')].map(dot => dot.getBoundingClientRect());
        const strip = document.querySelector('#{section} .field-strip').getBoundingClientRect();
        let hidden = 0;
        dots.forEach((a, i) => dots.slice(i + 1).forEach(b => {{ if (Math.hypot(a.x - b.x, a.y - b.y) < 7) hidden++; }}));
        const outside = dots.filter(d => d.top < strip.top || d.bottom > strip.bottom || d.left < strip.left - 4 || d.right > strip.right + 4).length;
        return [dots.length, hidden, outside, document.querySelectorAll('#{section} .field-strip .me').length];"""}], tmp_path)
    assert chart == [len(data["coaches"]), 0, 0, 1]


def test_the_opening_sinks_the_ball_and_clears_within_two_seconds_without_blocking_clicks(page_url, tmp_path):
    # Derek's done line (2026-12-06): within 2 seconds of opening the page, the court draws in
    # and the ball goes in; it must never get in the way of using the page.
    url, _ = page_url
    [opening] = in_chrome([open_page(url, PHONE, motion=True), {"run": """
        const rim = document.querySelector('.intro .rim').getBoundingClientRect();
        const rimX = rim.x + rim.width / 2, rimY = rim.y + rim.height / 2;
        let closest = Infinity, closestAt = null, blocked = false, goneAt = null;
        while (performance.now() < 2600) {
          const intro = document.querySelector('.intro');
          if (!intro) { goneAt = goneAt ?? performance.now(); break; }
          const ball = intro.querySelector('.ball').getBoundingClientRect();
          const away = Math.hypot(ball.x + ball.width / 2 - rimX, ball.y + ball.height / 2 - rimY);
          if (away < closest) { closest = away; closestAt = performance.now(); }
          if (document.elementFromPoint(innerWidth / 2, innerHeight / 2)?.closest('.intro')) blocked = true;
          await new Promise(resolve => setTimeout(resolve, 15));
        }
        // The opening starts when the page's script runs, just before parsing ends (domInteractive);
        // load time before that (fonts, a busy machine) is not the opening's own length.
        const started = performance.getEntriesByType('navigation')[0].domInteractive;
        return {closest, closestAt: closestAt - started, blocked, goneAt: goneAt && goneAt - started, sinceLoad: goneAt,
                courtLines: document.querySelectorAll('.intro .court > *').length};"""}], tmp_path)
    assert opening["closest"] < 5 and opening["closestAt"] < 1500  # the ball reaches the rim
    assert opening["goneAt"] is not None and opening["goneAt"] < 2000
    assert opening["sinceLoad"] < 3000  # and a slow load does not hide the page for long
    assert opening["blocked"] is False


def test_reduced_motion_skips_the_opening_and_shows_the_teams_at_once(page_url, tmp_path):
    url, _ = page_url
    [still] = in_chrome([open_page(url, PHONE), {"run": """
        return [document.querySelectorAll('.intro').length,
                [...document.querySelectorAll('#current-coaches .coach-box')].every(box => getComputedStyle(box).opacity === '1')];"""}], tmp_path)
    assert still == [0, True]


def test_counted_up_numbers_end_exactly_where_the_still_page_shows_them(page_url, tmp_path):
    url, data = page_url
    name = data["current_coaches"]["BOS"]
    read = "[...document.querySelectorAll('.tile .value, .move .chance')].map(node => node.textContent)"
    click = f"document.querySelector('.coach-box[data-coach=\"{name}\"]').click();"
    [counting, animated, still] = in_chrome([
        open_page(url, LAPTOP, motion=True),
        {"run": click + "await new Promise(resolve => setTimeout(resolve, 60)); return " + read},
        {"run": "await new Promise(resolve => setTimeout(resolve, 900)); return " + read},
        open_page(url, LAPTOP),
        {"run": click + "return " + read},
    ], tmp_path)
    assert animated == still and len(still) >= 4
    assert counting != still  # caught mid-count


@pytest.mark.parametrize("target", [".standout", "#current-coaches .coach-box:nth-child(4)"], ids=["standout", "team box"])
def test_a_tap_opens_the_coach_with_his_card_clear_of_the_pinned_strip(page_url, tmp_path, target):
    # Seen 2026-12-06: after a tap on a phone, the top 20px of the card sat under the pinned team
    # strip, which had grown taller (97px) than the room the card left for it (76px).
    url, _ = page_url
    [opened] = in_chrome([open_page(url, PHONE), {"run": f"""
        const tapped = document.querySelector("{target}");
        tapped.click();
        await new Promise(resolve => setTimeout(resolve, 900));
        const picker = document.getElementById('picker').getBoundingClientRect();
        const card = document.getElementById('card').getBoundingClientRect();
        return {{coach: tapped.dataset.coach, card: document.querySelector('.coach-head h2').textContent,
                picked: {PICKED}.map(box => box.dataset.coach),
                cardOnScreen: card.top >= picker.bottom - 1 && card.top < innerHeight / 2}};"""}], tmp_path)
    assert opened["card"] == opened["coach"] and opened["picked"] == [opened["coach"]]
    assert opened["cardOnScreen"] is True


@pytest.mark.parametrize("dark", [False, True], ids=["light", "dark"])
def test_every_team_fits_the_who_would_win_card_on_a_phone(page_url, tmp_path, dark):
    url, data = page_url
    # Every team at home and away (against the longest names), the benches included.
    [problems] = in_chrome([open_page(url, PHONE, dark), {"run": """
        const problems = [];
        const card = document.getElementById('matchup');
        const pick = team => card.querySelector(`.team-choice[data-team="${team}"]`).click();
        const teams = [...card.querySelectorAll('.team-choice')].map(choice => choice.dataset.team);
        for (const team of teams) {
          for (const [home, away] of [[team, team === 'MIN' ? 'POR' : 'MIN'], [team === 'POR' ? 'MIN' : 'POR', team]]) {
            card.querySelector('.slot[data-side="home"]').click(); pick(home);
            card.querySelector('.slot[data-side="away"]').click(); pick(away);
            const edge = card.getBoundingClientRect();
            if (document.documentElement.scrollWidth > innerWidth) problems.push(`${home}-${away}: page scrolls sideways`);
            if (!card.querySelector('.tape')) problems.push(`${home}-${away}: no benches`);
            // The text itself, not its box: a word that does not wrap spills out of a box that fits.
            const walker = document.createTreeWalker(card.querySelector('.matchup-result'), NodeFilter.SHOW_TEXT);
            const range = document.createRange();
            while (walker.nextNode()) {
              range.selectNodeContents(walker.currentNode);
              const box = range.getBoundingClientRect();
              const cell = walker.currentNode.parentElement.getBoundingClientRect();
              if (box.width && (box.right > Math.min(edge.right, cell.right) + 1 || box.left < Math.max(edge.left, cell.left) - 1)) {
                problems.push(`${home}-${away}: cut off: "${walker.currentNode.textContent.slice(0, 30)}"`);
                break;
              }
            }
          }
        }
        return problems;"""}], tmp_path)
    assert problems == []


def test_the_league_map_keeps_every_dot_inside_and_a_tap_opens_that_coach(page_url, tmp_path):
    url, data = page_url
    [mapped] = in_chrome([open_page(url, PHONE), {"run": """
        const frame = document.getElementById('map-frame').getBoundingClientRect();
        const dots = [...document.querySelectorAll('.map-dot')];
        const outside = dots.filter(dot => { const box = dot.getBoundingClientRect();
          return box.left < frame.left || box.right > frame.right || box.top < frame.top || box.bottom > frame.bottom; }).length;
        const target = dots.find(dot => dot.classList.contains('former'));
        target.click();
        await new Promise(resolve => setTimeout(resolve, 300));
        const opened = document.querySelector('.coach-head h2').textContent === target.dataset.coach;
        const ringed = [...document.querySelectorAll('.map-dot.picked')].map(dot => dot.dataset.coach).join() === target.dataset.coach;
        const labelsOut = [];  // every coach's name label stays inside the map
        for (const dot of dots) {
          dot.click();
          const label = document.querySelector('.map-name').getBoundingClientRect();
          const now = document.getElementById('map-frame').getBoundingClientRect();
          if (label.left < now.left || label.right > now.right) labelsOut.push(dot.dataset.coach);
        }
        return {dots: dots.length, outside, opened, ringed, labelsOut};"""}], tmp_path)
    assert mapped == {"dots": len(data["coaches"]), "outside": 0, "opened": True, "ringed": True, "labelsOut": []}


@pytest.mark.parametrize("dark", [False, True], ids=["light", "dark"])
def test_last_nights_games_fit_a_phone_and_a_tap_opens_the_coach(page_url, tmp_path, dark):
    # Derek, 2026-12-07: the top of the page should be the latest games.
    url, data = page_url
    [night] = in_chrome([open_page(url, PHONE, dark), {"run": """
        const section = document.getElementById('last-night');
        section.querySelectorAll('details').forEach(fold => { fold.open = true; });
        const problems = [];
        for (const game of section.querySelectorAll('.night-game')) {
          const box = game.getBoundingClientRect();
          const walker = document.createTreeWalker(game, NodeFilter.SHOW_TEXT);
          while (walker.nextNode()) {
            if (!walker.currentNode.textContent.trim()) continue;
            const range = document.createRange();
            range.selectNodeContents(walker.currentNode);
            const text = range.getBoundingClientRect();
            if (text.right > box.right + 1 || text.left < box.left - 1) problems.push(walker.currentNode.textContent);
          }
        }
        const name = [...section.querySelectorAll('.coach-name')].find(button =>
          DATA.coaches.some(coach => coach.name === button.dataset.coach));
        name.click();
        await new Promise(resolve => setTimeout(resolve, 100));
        return {shown: !section.hidden, games: section.querySelectorAll('.night-game').length, problems,
                sideways: document.documentElement.scrollWidth > innerWidth,
                opened: document.querySelector('.coach-head h2').textContent === name.dataset.coach};"""}], tmp_path)
    assert night == {"shown": True, "games": len(data["last_night"]["games"]), "problems": [],
                     "sideways": False, "opened": True}


def test_long_team_nicknames_stay_whole_in_the_who_would_win_slots(page_url, tmp_path):
    # "Timberwolves" broke mid-word ("TIMBERWOL / VES") in a phone's slot (seen 2026-12-08).
    url, _ = page_url
    [lines] = in_chrome([open_page(url, PHONE, False), {"run": """
        const card = document.getElementById('matchup');
        card.querySelector('[data-team="MIN"]').click();
        card.querySelector('[data-team="POR"]').click();
        return [...card.querySelectorAll('.slot-team')].map(name =>
          Math.round(name.getBoundingClientRect().height / parseFloat(getComputedStyle(name).lineHeight)));"""}], tmp_path)
    assert lines == [1, 1]
