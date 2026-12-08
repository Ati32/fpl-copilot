"""Tests for snapshots.py: dated copies of prices, ownership and team strength.

Small hand-made JSON stands in for the API. The database tests use DuckDB's
in-memory mode, or a temporary folder for the end-to-end refresh.
No internet needed. Run with:  uv run pytest
"""

from datetime import UTC, date, datetime, timedelta, timezone

import duckdb
import pytest

from fpl_copilot import ingest
from fpl_copilot.snapshots import (
    PLAYER_SCHEMA,
    SNAPSHOT_TABLES,
    save_bootstrap_snapshots,
    save_snapshot,
    snapshot_date,
    snapshot_frame,
)

MONDAY = datetime(2026, 12, 7, 9, 0, tzinfo=UTC)


def player(pid: int, now_cost: int = 55, **extra) -> dict:
    """One bootstrap `elements` entry with a few fields the snapshot keeps."""
    return {
        "id": pid, "code": 1000 + pid, "team": 1, "element_type": 2, "now_cost": now_cost,
        "selected_by_percent": "12.5", "form": "3.0", "ep_next": "4.1", "status": "a",
        "chance_of_playing_next_round": None, "news": "", "web_name": f"P{pid}",
        **extra,
    }  # fmt: skip


@pytest.fixture
def bootstrap() -> dict:
    """A tiny bootstrap-static answer: 2 players, 2 teams, 1 gameweek."""
    return {
        "events": [{"id": 1, "deadline_time": "2026-08-21T17:30:00Z", "is_current": True}],
        "elements": [player(10), player(20, now_cost=80)],
        "teams": [
            {"id": 1, "code": 3, "name": "Arsenal", "strength": None, "strength_attack_home": 1300},
            {
                "id": 2,
                "code": 11,
                "name": "Everton",
                "strength": None,
                "strength_attack_home": 1050,
            },
        ],
        "element_types": [{"id": 2, "singular_name_short": "DEF"}],
    }


def snapshot_for(records: list[dict], fetched_at: datetime = MONDAY):
    return snapshot_frame(
        records, PLAYER_SCHEMA, season="2026-27", fetched_at=fetched_at, gameweek=15
    )


# --- Pure helpers -----------------------------------------------------------


def test_snapshot_frame_has_key_then_schema_columns():
    df = snapshot_for([player(10)])
    expected = [col for col, _ in SNAPSHOT_TABLES["player_snapshots"]]
    assert list(df.columns) == expected
    assert "web_name" not in df.columns  # names aren't snapshotted


def test_snapshot_frame_fills_missing_api_columns_with_empty():
    df = snapshot_for([player(10)])  # the fake player has no penalties_order
    assert df["penalties_order"].isna().all()


def test_snapshot_date_uses_utc_day():
    late_evening_in_budapest = datetime(2026, 12, 8, 0, 30, tzinfo=timezone(timedelta(hours=1)))
    assert snapshot_date(late_evening_in_budapest) == date(2026, 12, 7)


# --- Database ---------------------------------------------------------------


def test_save_snapshot_casts_to_fixed_types():
    con = duckdb.connect()
    save_snapshot(con, "player_snapshots", snapshot_for([player(10)]))
    types = dict(
        con.execute("SELECT column_name, column_type FROM (DESCRIBE player_snapshots)").fetchall()
    )
    assert types["selected_by_percent"] == "DOUBLE"  # API sends it as text "12.5"
    assert types["penalties_order"] == "INTEGER"  # all empty, still a proper type
    assert types["snapshot_date"] == "DATE"
    value = con.execute("SELECT selected_by_percent FROM player_snapshots").fetchone()[0]
    assert value == pytest.approx(12.5)


def test_same_day_replaces_new_day_appends():
    con = duckdb.connect()
    save_snapshot(con, "player_snapshots", snapshot_for([player(10, now_cost=55)]))
    later_same_day = MONDAY + timedelta(hours=5)
    save_snapshot(con, "player_snapshots", snapshot_for([player(10, now_cost=56)], later_same_day))
    next_day = MONDAY + timedelta(days=1)
    save_snapshot(con, "player_snapshots", snapshot_for([player(10, now_cost=57)], next_day))

    rows = con.execute(
        "SELECT snapshot_date, now_cost FROM player_snapshots ORDER BY snapshot_date"
    ).fetchall()
    assert rows == [(date(2026, 12, 7), 56), (date(2026, 12, 8), 57)]


def test_deadline_day_keeps_before_and_after_snapshots():
    con = duckdb.connect()
    before = snapshot_frame(
        [player(10, status="d")], PLAYER_SCHEMA, season="2026-27", fetched_at=MONDAY, gameweek=15
    )
    after = snapshot_frame(
        [player(10, status="i")],
        PLAYER_SCHEMA,
        season="2026-27",
        fetched_at=MONDAY + timedelta(hours=8),
        gameweek=16,
    )
    save_snapshot(con, "player_snapshots", before)
    save_snapshot(con, "player_snapshots", after)
    rows = con.execute("SELECT gameweek, status FROM player_snapshots ORDER BY gameweek").fetchall()
    assert rows == [(15, "d"), (16, "i")]


def test_unexpected_value_becomes_null_instead_of_failing():
    con = duckdb.connect()
    save_snapshot(con, "player_snapshots", snapshot_for([player(10, now_cost="n/a")]))
    assert con.execute("SELECT now_cost FROM player_snapshots").fetchone()[0] is None


def test_save_bootstrap_snapshots_saves_players_and_teams(bootstrap):
    con = duckdb.connect()
    saved = save_bootstrap_snapshots(
        con, bootstrap, season="2026-27", fetched_at=MONDAY, gameweek=1
    )
    assert saved == {"player_snapshots": 2, "team_snapshots": 2}
    strength = con.execute(
        "SELECT name, strength_attack_home FROM team_snapshots ORDER BY id"
    ).fetchall()
    assert strength == [("Arsenal", 1300), ("Everton", 1050)]


# --- End to end: the refresh button -----------------------------------------


def test_run_ingest_saves_snapshot(tmp_path, monkeypatch, bootstrap):
    api = {
        "bootstrap-static/": bootstrap,
        "fixtures/": [{"id": 1, "event": 1, "team_h": 2, "team_a": 1, "finished": False}],
        "entry/1/event/1/picks/": {"picks": [{"element": 10, "position": 1}]},
    }
    monkeypatch.setattr(ingest, "get_json", lambda path: api[path])
    db = tmp_path / "test.duckdb"

    ingest.run_ingest(db_path=db, team_id=1)
    summary = ingest.run_ingest(db_path=db, team_id=1)  # second click, same day

    assert summary.snapshot_rows == 2
    with duckdb.connect(str(db)) as con:
        season, gameweek, n = con.execute(
            "SELECT season, gameweek, count(*) FROM player_snapshots GROUP BY ALL"
        ).fetchone()
    assert (season, gameweek, n) == ("2026-27", 1, 2)  # same day: replaced, not doubled
