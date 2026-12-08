"""Load the current season's per-match player rows from the FPL API into DuckDB.

Same shape as the past seasons in history.py, so the two stack into one view,
`all_gw` (see PLAN.md, Phase 1 step b).

Where the data comes from:
    bootstrap-static/        players (stable `code`, position, team, names), teams,
                             gameweek calendar (gives the season label)
    fixtures/                which matches are finished, and who played home/away
    element-summary/{id}/    one call per player: their row for every match so far

Design choices, in plain words:
- Every player is fetched, including those with 0 minutes so far. The
  historical files include them too, and "in the squad but didn't play"
  matters for the minutes model. About 670 calls at ~0.5 s = ~6 minutes.
- To avoid doing that on every click, the load is SKIPPED when no new match
  has finished since the last load (pass force=True to reload anyway).
- Only finished matches are kept: a match in progress has half-filled stats.
- The weekly team comes from the fixture (home side if `was_home`, else
  away side), so players who moved club mid-season get the right team on
  every row. Better than the pre-2020 history, which uses end-of-season team.
- After a load the `features` table is rebuilt too (features.py, ~5 s).
- Everything is downloaded first and written at the end, so a network
  failure half-way leaves the database exactly as it was.

Run from the project folder:  uv run python -m fpl_copilot.current_season
(add --force to reload even if nothing new has finished)
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from fpl_copilot.config import settings
from fpl_copilot.features import build_features
from fpl_copilot.fpl_api import get_json
from fpl_copilot.history import clean_season, refresh_all_gw_view, validate_history
from fpl_copilot.ingest import replace_table, season_label

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pure helpers (tested in tests/test_current_season.py)
# ---------------------------------------------------------------------------


def finished_fixture_ids(fixtures: list[dict[str, Any]]) -> set[int]:
    """IDs of matches that are over and whose stats are final."""
    return {int(f["id"]) for f in fixtures if f.get("finished")}


def match_rows(
    histories: list[list[dict[str, Any]]],
    fixtures: list[dict[str, Any]],
    team_names: dict[int, str],
) -> pd.DataFrame:
    """Combine the players' `history` lists into one merged_gw-style table.

    Args:
        histories: one `element-summary/{id}/["history"]` list per player.
        fixtures: the `fixtures/` answer (used for finished flags and teams).
        team_names: team id -> name, from bootstrap `teams`.

    Returns:
        One row per player per finished match, with the column names the
        historical files use (`GW` instead of `round`, plus `team`).
    """
    rows = pd.DataFrame([row for history in histories for row in history])
    if rows.empty:
        return rows
    rows = rows[rows["fixture"].isin(finished_fixture_ids(fixtures))]
    sides = pd.DataFrame(fixtures)[["id", "team_h", "team_a"]].rename(columns={"id": "fixture"})
    rows = rows.merge(sides, on="fixture", how="left", validate="many_to_one")
    team_id = rows["team_h"].where(rows["was_home"].astype(bool), rows["team_a"])
    rows["team"] = team_id.map(team_names)
    return rows.drop(columns=["team_h", "team_a"]).rename(columns={"round": "GW"})


# ---------------------------------------------------------------------------
# The whole job
# ---------------------------------------------------------------------------


@dataclass
class CurrentSeasonSummary:
    """What a load did, for printing in the terminal or the app."""

    season: str
    rows: int
    players: int
    finished_fixtures: int
    skipped: bool  # True when nothing new had finished, so nothing was downloaded


def last_loaded_fixture_count(con: duckdb.DuckDBPyConnection, season: str) -> int | None:
    """How many finished matches the previous load of this season saw (None if never loaded)."""
    con.execute(
        "CREATE TABLE IF NOT EXISTS current_gw_log "
        "(fetched_at TIMESTAMPTZ, season VARCHAR, finished_fixtures INTEGER, rows INTEGER)"
    )
    row = con.execute(
        "SELECT finished_fixtures FROM current_gw_log WHERE season = ? "
        "ORDER BY fetched_at DESC LIMIT 1",
        [season],
    ).fetchone()
    return None if row is None else int(row[0])


def check_season_rollover(con: duckdb.DuckDBPyConnection, season: str) -> None:
    """Stop if `current_gw` holds a season that isn't in `history_gw` yet.

    `current_gw` is replaced on every load. When a new season starts, that
    would silently drop the season that just ended, unless it has already
    been loaded into `history_gw` from the vaastav repo.

    Raises:
        RuntimeError: with what to do, if the old season would be lost.
    """
    query = "SELECT table_name FROM information_schema.tables"
    tables = {row[0] for row in con.execute(query).fetchall()}
    if "current_gw" not in tables:
        return
    old = {row[0] for row in con.execute("SELECT DISTINCT season FROM current_gw").fetchall()}
    archived: set[str] = set()
    if "history_gw" in tables:
        query = "SELECT DISTINCT season FROM history_gw"
        archived = {row[0] for row in con.execute(query).fetchall()}
    at_risk = sorted(old - {season} - archived)
    if at_risk:
        raise RuntimeError(
            f"Loading {season} would drop {', '.join(at_risk)} from the database. "
            "First add the finished season to HISTORY_SEASONS in history.py and run "
            "`uv run python -m fpl_copilot.history` (once vaastav has published it)."
        )


def load_current_season(
    db_path: Path | None = None,
    fetch: Callable[[str], Any] = get_json,
    force: bool = False,
) -> CurrentSeasonSummary:
    """Download this season's per-match rows for every player and save `current_gw`.

    Args:
        db_path: DuckDB file. Defaults to `settings.db_path`.
        fetch: Function endpoint -> JSON. Defaults to the real API; tests
            pass a fake one.
        force: Reload even if no new match has finished since the last load.
    """
    db_path = db_path or settings.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)

    bootstrap = fetch("bootstrap-static/")
    fixtures = fetch("fixtures/")
    season = season_label(bootstrap["events"])
    n_finished = len(finished_fixture_ids(fixtures))

    with duckdb.connect(str(db_path)) as con:
        check_season_rollover(con, season)
        previous = last_loaded_fixture_count(con, season)
    if not force and previous == n_finished:
        log.info("No new finished matches since the last load (%s); skipping.", n_finished)
        return CurrentSeasonSummary(season, 0, 0, n_finished, skipped=True)

    # 1. Download: one call per player (the slow part).
    players = bootstrap["elements"]
    histories = []
    for i, player in enumerate(players, start=1):
        histories.append(fetch(f"element-summary/{player['id']}/")["history"])
        if i % 100 == 0:
            log.info("Fetched %s / %s players", i, len(players))

    # 2. Reshape with the same cleaning as the past seasons, then check the contract.
    team_names = {int(t["id"]): t["name"] for t in bootstrap["teams"]}
    gw = match_rows(histories, fixtures, team_names)
    if gw.empty:  # before the first match of the season: nothing to save yet
        log.info("No finished matches yet in %s; nothing to save.", season)
        return CurrentSeasonSummary(season, 0, 0, n_finished, skipped=True)
    players_raw = pd.DataFrame(players)
    teams_frame = pd.DataFrame(
        {"season": season, "team": list(team_names), "team_name": list(team_names.values())}
    )
    current = clean_season(gw, players_raw, teams_frame, season)
    validate_history(current)

    # 3. Write table, log, view and feature table together: all of it is saved,
    #    or none of it. The feature table is rebuilt because new matches change it.
    with duckdb.connect(str(db_path)) as con:
        con.begin()
        replace_table(con, "current_gw", current)
        last_loaded_fixture_count(con, season)  # makes sure the log table exists
        con.execute(
            "INSERT INTO current_gw_log VALUES (?, ?, ?, ?)",
            [datetime.now(UTC), season, n_finished, len(current)],
        )
        refresh_all_gw_view(con)
        build_features(con)
        con.commit()

    return CurrentSeasonSummary(
        season=season,
        rows=len(current),
        players=int(current["code"].nunique()),
        finished_fixtures=n_finished,
        skipped=False,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = load_current_season(force="--force" in sys.argv)
    if summary.skipped:
        print(f"{summary.season}: up to date ({summary.finished_fixtures} finished matches).")
    else:
        print(
            f"{summary.season}: {summary.rows:,} rows, {summary.players} players, "
            f"{summary.finished_fixtures} finished matches -> {settings.db_path}"
        )
