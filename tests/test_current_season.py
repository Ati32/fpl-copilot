"""Tests for current_season.py: this season's rows from the FPL API.

A fake `fetch` function stands in for the API: it answers each endpoint
with small hand-made JSON shaped like the real answers. A temporary folder
holds the test database. No internet needed. Run with:  uv run pytest
"""

import duckdb
import pytest

from fpl_copilot.current_season import (
    finished_fixture_ids,
    load_current_season,
    match_rows,
    season_label,
)
from fpl_copilot.history import OUTPUT_COLUMNS
from fpl_copilot.ingest import replace_table

TEAMS = {1: "Arsenal", 2: "Everton"}


def history_row(element: int, fixture: int, gw: int, was_home: bool, minutes: int) -> dict:
    """One `element-summary` history entry with the fields the loader uses."""
    return {
        "element": element, "fixture": fixture, "round": gw, "was_home": was_home,
        "opponent_team": 1 if not was_home else 2, "kickoff_time": "2026-08-22T14:00:00Z",
        "team_h_score": 2, "team_a_score": 1, "minutes": minutes, "total_points": 2,
        "expected_goals": "0.10", "defensive_contribution": 9, "value": 55,
    }  # fmt: skip


@pytest.fixture
def fixtures_json() -> list[dict]:
    """Fixture 1 finished (Everton home v Arsenal), fixture 2 still in progress."""
    return [
        {"id": 1, "event": 1, "team_h": 2, "team_a": 1, "finished": True},
        {"id": 2, "event": 2, "team_h": 1, "team_a": 2, "finished": False},
    ]


@pytest.fixture
def api(fixtures_json) -> dict:
    """Every endpoint the loader calls, as {endpoint: JSON}."""
    return {
        "bootstrap-static/": {
            "events": [{"id": 1, "deadline_time": "2026-08-21T17:30:00Z"}],
            "teams": [{"id": k, "name": v} for k, v in TEAMS.items()],
            "elements": [
                {
                    "id": 10,
                    "code": 1010,
                    "element_type": 2,
                    "team": 2,
                    "first_name": "James",
                    "second_name": "Tarkowski",
                    "web_name": "Tarkowski",
                },
                {
                    "id": 20,
                    "code": 2020,
                    "element_type": 3,
                    "team": 1,
                    "first_name": "Bench",
                    "second_name": "Warmer",
                    "web_name": "Warmer",
                },
            ],  # fmt: skip
        },
        "fixtures/": fixtures_json,
        "element-summary/10/": {
            "history": [history_row(10, 1, 1, True, 90), history_row(10, 2, 2, False, 30)]
        },
        "element-summary/20/": {"history": [history_row(20, 1, 1, False, 0)]},
    }


@pytest.fixture
def fake_fetch(api):
    """A stand-in for get_json that records which endpoints were called."""

    def fetch(endpoint: str):
        fetch.calls.append(endpoint)
        return api[endpoint]

    fetch.calls = []
    return fetch


# --- Pure helpers -----------------------------------------------------------------


def test_season_label():
    assert season_label([{"deadline_time": "2026-08-21T17:30:00Z"}]) == "2026-27"


def test_finished_fixture_ids(fixtures_json):
    assert finished_fixture_ids(fixtures_json) == {1}


def test_match_rows_keeps_finished_and_sets_team(api, fixtures_json):
    histories = [api["element-summary/10/"]["history"], api["element-summary/20/"]["history"]]
    rows = match_rows(histories, fixtures_json, TEAMS)
    assert len(rows) == 2  # the in-progress fixture 2 is dropped
    assert "GW" in rows and "round" not in rows  # renamed like the historical files
    teams = dict(zip(rows["element"], rows["team"], strict=True))
    assert teams == {10: "Everton", 20: "Arsenal"}  # home side vs away side of fixture 1


# --- The whole job ----------------------------------------------------------------


def test_load_writes_rows_then_skips_when_nothing_new(tmp_path, fake_fetch):
    db_path = tmp_path / "test.duckdb"
    first = load_current_season(db_path=db_path, fetch=fake_fetch)
    assert not first.skipped
    assert (first.season, first.rows, first.players) == ("2026-27", 2, 2)

    with duckdb.connect(str(db_path)) as con:
        cols = [row[0] for row in con.execute("DESCRIBE current_gw").fetchall()]
        zero_min = con.execute("SELECT minutes FROM current_gw WHERE code = 2020").fetchone()[0]
    assert cols == OUTPUT_COLUMNS  # same columns as history_gw
    assert zero_min == 0  # unused squad players are kept

    n_calls = len(fake_fetch.calls)
    second = load_current_season(db_path=db_path, fetch=fake_fetch)
    assert second.skipped
    assert len(fake_fetch.calls) == n_calls + 2  # only bootstrap + fixtures, no player calls

    forced = load_current_season(db_path=db_path, fetch=fake_fetch, force=True)
    assert not forced.skipped


def test_all_gw_view_stacks_history_and_current(tmp_path, fake_fetch):
    db_path = tmp_path / "test.duckdb"
    load_current_season(db_path=db_path, fetch=fake_fetch)
    with duckdb.connect(str(db_path)) as con:
        # Pretend last season looked the same, then reload so the view includes both.
        past = con.execute("SELECT * FROM current_gw").df()
        past = past.assign(season="2025-26", season_start=2025, gw=38)  # last season's final GW
        replace_table(con, "history_gw", past)
    load_current_season(db_path=db_path, fetch=fake_fetch, force=True)

    with duckdb.connect(str(db_path)) as con:
        counts = dict(con.execute("SELECT season, count(*) FROM all_gw GROUP BY 1").fetchall())
        features = dict(con.execute("SELECT season, count(*) FROM features GROUP BY 1").fetchall())
        carried = con.execute(
            "SELECT x_l5_matches FROM features WHERE season = '2026-27' AND code = 1010"
        ).fetchone()[0]
    assert counts == {"2025-26": 2, "2026-27": 2}
    assert features == counts  # features rebuilt over both seasons
    assert carried == 1  # GW1 of the new season sees the end of the last one


def test_new_season_refuses_to_drop_the_previous_one(tmp_path, fake_fetch):
    db_path = tmp_path / "test.duckdb"
    load_current_season(db_path=db_path, fetch=fake_fetch)
    with duckdb.connect(str(db_path)) as con:  # pretend the loaded season was last year's
        con.execute("UPDATE current_gw SET season = '2025-26'")
    with pytest.raises(RuntimeError, match="2025-26"):
        load_current_season(db_path=db_path, fetch=fake_fetch, force=True)
