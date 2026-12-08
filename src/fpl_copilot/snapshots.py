"""Dated snapshots: keep a copy of the things the FPL API only shows "as of now".

`bootstrap-static/` always describes the present: today's price, today's
ownership, today's injury news. The `players` and `teams` tables are
overwritten on every refresh, so yesterday's values would be lost. This
module saves a copy on every refresh, so we build our own history over
time (PLAN.md, Phase 1 step c):

    player_snapshots   one row per player per day: price, ownership,
                       transfers, availability, form, set-piece duties
    team_snapshots     one row per team per day: FPL's strength ratings

Why this matters later:
- Price and ownership history (Phase 3: transfer timing, points per million).
- Injury flags and news as they were *before* a deadline. The match rows
  only show who played, not who was flagged 75% beforehand.
- Team strength ratings and set-piece order change during the season. The
  feature table (step d) must use the value known at the time, not today's.
- Phase 3 will add our own predictions, keyed the same way, for the
  "predicted vs actual" page.

Design choices, in plain words:
- At most one snapshot per day and gameweek. Prices change at most once a
  day (overnight UK time), so a second refresh on the same day REPLACES that
  day's rows instead of adding duplicates. The date is the UTC date of the
  refresh. On deadline day the current gameweek changes at the deadline, so
  a refresh before it and one after it are BOTH kept: the pre-deadline
  injury flags and news are exactly what the models will need.
- Fixed column list and types. The API sometimes sends a column that is
  empty for everyone (e.g. team `strength`). If we let DuckDB guess types
  from the data, an all-empty column would get type NULL and break every
  later insert. So the table is created from SCHEMA below, and a column
  the API stops sending is stored as NULL instead of failing the refresh.
- Only columns that change over time are kept. Names and birth dates stay
  in `players`, and season totals can be rebuilt from the match rows.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import duckdb
import pandas as pd

# Columns every snapshot table starts with: when, and which gameweek was current.
KEY_SCHEMA: list[tuple[str, str]] = [
    ("season", "VARCHAR"),  # e.g. '2026-27'
    ("snapshot_date", "DATE"),  # UTC date of the refresh; one snapshot per day
    ("fetched_at", "TIMESTAMPTZ"),  # exact time of the refresh
    ("gameweek", "INTEGER"),  # gameweek whose deadline last passed (NULL pre-season)
]

# Per-player columns, as named in bootstrap-static `elements`.
PLAYER_SCHEMA: list[tuple[str, str]] = [
    ("code", "INTEGER"),  # stable player ID across seasons (joins to all_gw.code)
    ("id", "INTEGER"),  # this season's ID (joins to players.id)
    ("team", "INTEGER"),  # current club (teams.id)
    ("element_type", "INTEGER"),  # 1 GK, 2 DEF, 3 MID, 4 FWD
    ("now_cost", "INTEGER"),  # price in tenths of a million: 62 = £6.2m
    ("cost_change_event", "INTEGER"),  # price change since this gameweek's deadline
    ("selected_by_percent", "DOUBLE"),  # ownership, %
    ("transfers_in_event", "INTEGER"),  # transfers in since this gameweek's deadline
    ("transfers_out_event", "INTEGER"),
    ("status", "VARCHAR"),  # a available, d doubtful, i injured, s suspended, u unavailable
    ("chance_of_playing_next_round", "INTEGER"),  # 0/25/50/75/100, NULL = no flag
    ("news", "VARCHAR"),
    ("form", "DOUBLE"),  # FPL's own form: avg points over the last 30 days
    ("ep_next", "DOUBLE"),  # FPL's own expected points (a benchmark for ours)
    ("total_points", "INTEGER"),
    ("minutes", "INTEGER"),
    ("penalties_order", "INTEGER"),  # 1 = first-choice taker, NULL = not on the list
    ("direct_freekicks_order", "INTEGER"),
    ("corners_and_indirect_freekicks_order", "INTEGER"),
]

# Per-team columns, as named in bootstrap-static `teams`.
TEAM_SCHEMA: list[tuple[str, str]] = [
    ("id", "INTEGER"),  # this season's team ID (teams.id)
    ("code", "INTEGER"),  # stable team ID across seasons
    ("name", "VARCHAR"),
    ("position", "INTEGER"),  # league position
    ("strength_overall_home", "INTEGER"),
    ("strength_overall_away", "INTEGER"),
    ("strength_attack_home", "INTEGER"),
    ("strength_attack_away", "INTEGER"),
    ("strength_defence_home", "INTEGER"),
    ("strength_defence_away", "INTEGER"),
]

SNAPSHOT_TABLES: dict[str, list[tuple[str, str]]] = {
    "player_snapshots": KEY_SCHEMA + PLAYER_SCHEMA,
    "team_snapshots": KEY_SCHEMA + TEAM_SCHEMA,
}


# ---------------------------------------------------------------------------
# Pure helpers (tested in tests/test_snapshots.py)
# ---------------------------------------------------------------------------


def snapshot_frame(
    records: list[dict[str, Any]],
    schema: list[tuple[str, str]],
    *,
    season: str,
    fetched_at: datetime,
    gameweek: int | None,
) -> pd.DataFrame:
    """Keep the schema's columns from `records` and stamp them with the key columns.

    Args:
        records: e.g. `bootstrap["elements"]`, one dict per player.
        schema: PLAYER_SCHEMA or TEAM_SCHEMA. Columns missing from the API
            answer become empty (NULL) instead of raising an error.
        season: season label, e.g. '2026-27'.
        fetched_at: when the data was downloaded (timezone-aware, UTC).
        gameweek: the current gameweek, or None before the season starts.

    Returns:
        One row per record: the key columns, then the schema's columns in order.
        Types are not fixed here; the database does that on insert.
    """
    columns = [name for name, _ in schema]
    df = pd.DataFrame(records).reindex(columns=columns)  # missing columns -> all NaN
    df.insert(0, "gameweek", gameweek)
    df.insert(0, "fetched_at", fetched_at)
    df.insert(0, "snapshot_date", snapshot_date(fetched_at))
    df.insert(0, "season", season)
    return df


def snapshot_date(fetched_at: datetime) -> date:
    """The day a snapshot belongs to: the UTC calendar date of the refresh."""
    return pd.Timestamp(fetched_at).tz_convert("UTC").date()


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------


def create_snapshot_table(
    con: duckdb.DuckDBPyConnection, name: str, schema: list[tuple[str, str]]
) -> None:
    """Create table `name` with the fixed column types, if it doesn't exist yet."""
    columns = ", ".join(f"{col} {sql_type}" for col, sql_type in schema)
    con.execute(f"CREATE TABLE IF NOT EXISTS {name} ({columns})")


def save_snapshot(con: duckdb.DuckDBPyConnection, name: str, df: pd.DataFrame) -> None:
    """Save a snapshot into table `name`, replacing earlier rows of the same day and gameweek.

    Every value is converted to the column's type from SNAPSHOT_TABLES with
    TRY_CAST: a value that can't be converted (e.g. text where a number was
    expected) becomes NULL instead of failing the whole refresh.

    Args:
        con: open DuckDB connection (the caller handles the transaction).
        name: a key of SNAPSHOT_TABLES.
        df: from `snapshot_frame`, all rows for one (season, snapshot_date, gameweek).
    """
    schema = SNAPSHOT_TABLES[name]
    create_snapshot_table(con, name, schema)
    season = str(df["season"].iloc[0])
    day = df["snapshot_date"].iloc[0]
    gameweek = df["gameweek"].iloc[0]
    gameweek = None if pd.isna(gameweek) else int(gameweek)
    casts = ", ".join(f"TRY_CAST({col} AS {sql_type}) AS {col}" for col, sql_type in schema)
    con.register("incoming", df)
    con.execute(
        f"DELETE FROM {name} WHERE season = ? AND snapshot_date = ? "
        "AND gameweek IS NOT DISTINCT FROM ?",  # also matches NULL = NULL (pre-season)
        [season, day, gameweek],
    )
    con.execute(f"INSERT INTO {name} BY NAME SELECT {casts} FROM incoming")
    con.unregister("incoming")


def save_bootstrap_snapshots(
    con: duckdb.DuckDBPyConnection,
    bootstrap: dict[str, Any],
    *,
    season: str,
    fetched_at: datetime,
    gameweek: int | None,
) -> dict[str, int]:
    """Save today's player and team snapshots from one bootstrap-static answer.

    Returns:
        Rows saved per table, e.g. {"player_snapshots": 690, "team_snapshots": 20}.
    """
    sources = {
        "player_snapshots": (bootstrap["elements"], PLAYER_SCHEMA),
        "team_snapshots": (bootstrap["teams"], TEAM_SCHEMA),
    }
    saved = {}
    for name, (records, schema) in sources.items():
        df = snapshot_frame(
            records, schema, season=season, fetched_at=fetched_at, gameweek=gameweek
        )
        save_snapshot(con, name, df)
        saved[name] = len(df)
    return saved
