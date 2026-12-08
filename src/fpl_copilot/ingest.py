"""Download FPL data and save it into the DuckDB file.

What gets loaded (Phase 0):
    bootstrap-static/  ->  players, teams, positions, gameweeks
    fixtures/          ->  fixtures
    entry/{team}/event/{gw}/picks/  ->  my_picks, my_gameweek  (current gameweek)
    (each run)         ->  refresh_log  (when we refreshed, and which gameweek)
    (each run)         ->  player_snapshots, team_snapshots  (dated copies; see snapshots.py)

Design choices, in plain words:
- Reference tables (players, teams, ...) are REPLACED on every run, so
  they always show the latest state. The values that change over time
  (price, ownership, injury news, team strength) are also copied into
  dated snapshot tables, one snapshot per day (snapshots.py).
- Your picks are stored PER GAMEWEEK: re-running replaces that gameweek's
  rows only, so earlier gameweeks pile up into your own history for free.
- Columns that hold nested lists/dicts (e.g. per-match stats inside
  fixtures) are dropped; the flat columns are what we need, and Phase 1
  will unpack the nested ones it actually uses.
- Database connections are opened, used and closed straight away. DuckDB
  allows only one writer at a time, so holding a connection open in the
  app would block a refresh.

Run from the project folder:  uv run python -m fpl_copilot.ingest
The Streamlit "Update data" button calls `run_ingest()` too.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from fpl_copilot.config import settings
from fpl_copilot.fpl_api import get_json
from fpl_copilot.snapshots import save_bootstrap_snapshots

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure helpers: no network, no database. Easy to test (see tests/).
# ---------------------------------------------------------------------------


def to_flat_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Turn a list of JSON objects into a table, keeping only flat columns.

    A column is dropped if any of its values is a list or a dict, because
    those don't fit in one table cell nicely.

    Args:
        records: e.g. `bootstrap["elements"]`, one dict per player.

    Returns:
        A DataFrame with one row per record and only scalar columns.
    """
    df = pd.DataFrame(records)
    nested = [col for col in df.columns if df[col].map(lambda v: isinstance(v, (list, dict))).any()]
    return df.drop(columns=nested)


def current_gameweek(events: list[dict[str, Any]]) -> int | None:
    """Return the gameweek whose deadline most recently passed.

    The FPL API marks it with `is_current: true`. Before the season starts
    no gameweek is current, so we return None.

    Args:
        events: `bootstrap["events"]`, one dict per gameweek.
    """
    for event in events:
        if event.get("is_current"):
            return int(event["id"])
    return None


def season_label(events: list[dict[str, Any]]) -> str:
    """Return the season label from the gameweek calendar, e.g. '2026-27'.

    The first gameweek's deadline is in August of the season's start year.
    """
    year = int(events[0]["deadline_time"][:4])
    return f"{year}-{(year + 1) % 100:02d}"


def picks_frame(picks_json: dict[str, Any], gameweek: int) -> pd.DataFrame:
    """Build the `my_picks` table (15 rows) from the picks endpoint.

    Field meanings: `element` = player ID (joins to players.id),
    `position` = slot 1-15 (1-11 starting XI, 12-15 bench in order),
    `multiplier` = 0 bench, 1 playing, 2 captain, 3 triple captain.
    """
    df = pd.DataFrame(picks_json["picks"])
    df.insert(0, "gameweek", gameweek)
    return df


def gameweek_summary_frame(picks_json: dict[str, Any], gameweek: int) -> pd.DataFrame:
    """Build the one-row `my_gameweek` table: points, bank, team value, chip.

    The API stores money in tenths of a million: bank 15 means £1.5m.
    """
    row = dict(picks_json.get("entry_history", {}))
    row["gameweek"] = gameweek
    row["active_chip"] = picks_json.get("active_chip")
    return pd.DataFrame([row])


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------


def replace_table(con: duckdb.DuckDBPyConnection, name: str, df: pd.DataFrame) -> None:
    """Overwrite table `name` with the contents of `df`.

    DuckDB can read a pandas DataFrame directly when it's registered
    under a name, so no CSV or row-by-row inserts are needed.
    """
    con.register("incoming", df)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM incoming")
    con.unregister("incoming")


def upsert_gameweek(con: duckdb.DuckDBPyConnection, name: str, df: pd.DataFrame) -> None:
    """Replace one gameweek's rows in table `name`, keeping all other gameweeks.

    Creates the table on first use. Assumes `df` has a `gameweek` column with
    a single value. If the API adds a new column later, the safe fix is to
    drop the table and let it be recreated.
    """
    gameweek = int(df["gameweek"].iloc[0])
    con.register("incoming", df)
    con.execute(f"CREATE TABLE IF NOT EXISTS {name} AS SELECT * FROM incoming LIMIT 0")
    con.execute(f"DELETE FROM {name} WHERE gameweek = ?", [gameweek])
    con.execute(f"INSERT INTO {name} BY NAME SELECT * FROM incoming")
    con.unregister("incoming")


# ---------------------------------------------------------------------------
# The whole job
# ---------------------------------------------------------------------------


@dataclass
class IngestSummary:
    """What a refresh did, for printing in the terminal or the app."""

    gameweek: int | None
    players: int
    fixtures: int
    picks: int
    fetched_at: datetime
    snapshot_rows: int = 0  # player rows saved to today's snapshot


def run_ingest(db_path: Path | None = None, team_id: int | None = None) -> IngestSummary:
    """Download the Phase 0 endpoints, save them into DuckDB, and save today's snapshot.

    Args:
        db_path: DuckDB file to write. Defaults to `settings.db_path`.
        team_id: FPL team to load picks for. Defaults to `settings.team_id`.

    Returns:
        Counts of what was loaded and the current gameweek.
    """
    db_path = db_path or settings.db_path
    team_id = team_id or settings.team_id
    fetched_at = datetime.now(UTC)

    # 1. Download first, write later: if the network fails half-way, the
    #    database is left exactly as it was.
    log.info("Downloading bootstrap-static and fixtures")
    bootstrap = get_json("bootstrap-static/")
    fixtures = get_json("fixtures/")

    gameweek = current_gameweek(bootstrap["events"])
    picks_json = None
    if gameweek is not None:
        log.info("Downloading picks for team %s, gameweek %s", team_id, gameweek)
        picks_json = get_json(f"entry/{team_id}/event/{gameweek}/picks/")

    # 2. Reshape into tables.
    tables = {
        "players": to_flat_frame(bootstrap["elements"]),
        "teams": to_flat_frame(bootstrap["teams"]),
        "positions": to_flat_frame(bootstrap["element_types"]),
        "gameweeks": to_flat_frame(bootstrap["events"]),
        "fixtures": to_flat_frame(fixtures),
    }

    # 3. Write everything in one transaction: all of it is saved, or none of it.
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as con:
        con.begin()
        for name, df in tables.items():
            replace_table(con, name, df)
        n_picks = 0
        if picks_json is not None and gameweek is not None:
            picks = picks_frame(picks_json, gameweek)
            upsert_gameweek(con, "my_picks", picks)
            upsert_gameweek(con, "my_gameweek", gameweek_summary_frame(picks_json, gameweek))
            n_picks = len(picks)
        con.execute(
            "CREATE TABLE IF NOT EXISTS refresh_log "
            "(fetched_at TIMESTAMPTZ, gameweek INTEGER, team_id INTEGER)"
        )
        con.execute("INSERT INTO refresh_log VALUES (?, ?, ?)", [fetched_at, gameweek, team_id])
        saved = save_bootstrap_snapshots(
            con,
            bootstrap,
            season=season_label(bootstrap["events"]),
            fetched_at=fetched_at,
            gameweek=gameweek,
        )
        con.commit()

    return IngestSummary(
        gameweek=gameweek,
        players=len(tables["players"]),
        fixtures=len(tables["fixtures"]),
        picks=n_picks,
        fetched_at=fetched_at,
        snapshot_rows=saved["player_snapshots"],
    )


if __name__ == "__main__":
    # Lets you run this file directly: `uv run python -m fpl_copilot.ingest`
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = run_ingest()
    print(
        f"Gameweek {summary.gameweek}: {summary.players} players, "
        f"{summary.fixtures} fixtures, {summary.picks} picks, "
        f"{summary.snapshot_rows} player snapshot rows -> {settings.db_path}"
    )
