"""Tests for the pure helpers in ingest.py and the database write logic.

No internet needed: we feed in small, hand-made JSON shaped like the real
API answers. The database tests use DuckDB's in-memory mode (nothing is
written to disk). Run with:  uv run pytest
"""

import duckdb
import pandas as pd

from fpl_copilot.ingest import current_gameweek, picks_frame, to_flat_frame, upsert_gameweek


def test_current_gameweek_finds_flagged_event():
    events = [{"id": 1, "is_current": False}, {"id": 2, "is_current": True}]
    assert current_gameweek(events) == 2


def test_current_gameweek_is_none_before_season():
    assert current_gameweek([{"id": 1, "is_current": False}]) is None


def test_to_flat_frame_drops_nested_columns():
    records = [{"id": 1, "name": "A", "stats": [{"x": 1}]}, {"id": 2, "name": "B", "stats": []}]
    df = to_flat_frame(records)
    assert list(df.columns) == ["id", "name"]


def test_upsert_gameweek_replaces_only_that_gameweek():
    picks_json = {"picks": [{"element": 10, "position": 1}, {"element": 20, "position": 2}]}
    con = duckdb.connect()  # in-memory database
    upsert_gameweek(con, "my_picks", picks_frame(picks_json, gameweek=1))
    upsert_gameweek(con, "my_picks", picks_frame(picks_json, gameweek=2))
    upsert_gameweek(con, "my_picks", picks_frame(picks_json, gameweek=2))  # re-run of GW2

    counts = con.execute(
        "SELECT gameweek, count(*) AS n FROM my_picks GROUP BY gameweek ORDER BY gameweek"
    ).df()
    expected = pd.DataFrame({"gameweek": [1, 2], "n": [2, 2]})
    assert counts.astype("int64").equals(expected)
