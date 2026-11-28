"""Read-only SQL used by the Streamlit app.

Keeping SQL here (not inside app.py) means the app file stays about layout,
and the same queries can be reused from notebooks or tests.
Each function opens a read-only connection and closes it straight away,
so a refresh (which needs to write) is never blocked by the app.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from fpl_copilot.config import settings

# Money in the API is in tenths of a million (now_cost 105 = £10.5m),
# hence the "/ 10.0" below.
SQUAD_SQL = """
SELECT
    pk.position                      AS slot,         -- 1-11 starters, 12-15 bench
    pl.web_name                      AS player,
    pos.singular_name_short          AS pos,          -- GKP / DEF / MID / FWD
    t.short_name                     AS team,
    pl.now_cost / 10.0               AS price_m,
    pl.total_points                  AS season_pts,
    CAST(pl.form AS DOUBLE)          AS form,         -- API sends form as text
    CAST(pl.selected_by_percent AS DOUBLE) AS owned_pct,
    pk.is_captain,
    pk.is_vice_captain,
    pl.status,                       -- a available, d doubtful, i injured, s suspended
    pl.news
FROM my_picks AS pk
JOIN players   AS pl  ON pl.id  = pk.element
JOIN teams     AS t   ON t.id   = pl.team
JOIN positions AS pos ON pos.id = pl.element_type
WHERE pk.gameweek = ?
ORDER BY pk.position
"""


def database_ready(db_path: Path | None = None) -> bool:
    """Return True if the DuckDB file exists and holds picks."""
    db_path = db_path or settings.db_path
    if not db_path.exists():
        return False
    with duckdb.connect(str(db_path), read_only=True) as con:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    return "my_picks" in tables


def latest_gameweek(db_path: Path | None = None) -> int:
    """Return the most recent gameweek we have picks for."""
    with duckdb.connect(str(db_path or settings.db_path), read_only=True) as con:
        return int(con.execute("SELECT max(gameweek) FROM my_picks").fetchone()[0])


def load_squad(gameweek: int, db_path: Path | None = None) -> pd.DataFrame:
    """Return your 15 players for `gameweek`, in slot order, with key stats."""
    with duckdb.connect(str(db_path or settings.db_path), read_only=True) as con:
        return con.execute(SQUAD_SQL, [gameweek]).df()


def load_gameweek_summary(gameweek: int, db_path: Path | None = None) -> dict:
    """Return points, rank, bank and team value for `gameweek` as a dict."""
    sql = """
        SELECT points, total_points, overall_rank, bank / 10.0 AS bank_m,
               value / 10.0 AS value_m, event_transfers, active_chip
        FROM my_gameweek WHERE gameweek = ?
    """
    with duckdb.connect(str(db_path or settings.db_path), read_only=True) as con:
        df = con.execute(sql, [gameweek]).df()
    return df.iloc[0].to_dict() if len(df) else {}


def last_refresh(db_path: Path | None = None) -> str | None:
    """Return when the data was last refreshed, as readable text."""
    with duckdb.connect(str(db_path or settings.db_path), read_only=True) as con:
        value = con.execute("SELECT max(fetched_at) FROM refresh_log").fetchone()[0]
    return value.strftime("%Y-%m-%d %H:%M") if value else None
