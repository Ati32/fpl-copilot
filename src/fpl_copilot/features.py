"""Build the feature table: for every player-match, what we knew before the deadline.

This is PLAN.md Phase 1 step (d). The Phase 2 models read the `features`
table. Each row describes one player in one match and has three kinds of column:

    identity   season, code, fixture, gw, position, team, opponent, ...
    features   x_...   information known BEFORE that gameweek's deadline
    targets    y_...   what actually happened in the match (what models predict)

Where the data comes from: the `all_gw` view (past seasons + this season).

The one rule that matters: no peeking into the future
------------------------------------------------------
A feature for a match in gameweek k may only use matches from gameweeks
BEFORE k. Matches earlier in the same gameweek don't count either: in a
double gameweek both matches are after the deadline, so when you pick your
team you know neither result. The rolling windows therefore count
*gameweeks*, not matches, and always stop one gameweek short:

    "last 5 gameweeks" = gameweeks k-5 .. k-1   (SQL: RANGE 5 PRECEDING .. 1 PRECEDING)

Gameweeks are numbered on one continuous scale across seasons
(`gw_index` = season start year * 38 + gw). That has three effects:
- in gameweek 2 of a new season, the window also sees the end of last season;
- a blank gameweek simply contributes no matches;
- a team or player absent for a season or more drops out of the window, so
  a promoted team's last top-flight season, years ago, is never used.

Feature families (window lengths in PLAYER_WINDOWS and TEAM_WINDOW):
- Player volume: average minutes, share of matches played / with 60+ minutes,
  average points (the plan's "last-5 average" baseline is `x_l5_points`).
- Last gameweek only: matches, average minutes and share with 60+ minutes in
  the gameweek just before this one (`x_l1_*`). "Played 90 last week" is the
  sharpest pre-deadline sign of a start; it is diluted in the 5/10 averages.
  60+ minutes stands in for "started", which the data has only from 2022-23.
  In a blank gameweek `x_l1_matches` is 0 and the other two are empty.
- Player per-90 rates: goals, assists, xG, xA, threat, creativity, bonus,
  BPS, saves, goals conceded, DefCon actions. NULL when the window holds
  fewer than 90 minutes, because one goal in a 10-minute cameo is not a
  rate of 9 per 90. xG/xA are NULL before 2022-23, DefCon before 2025-26.
- Player rates per 60-minute match: DefCon hit rate, clean-sheet rate.
- Team and opponent strength from our own results: goals and xG for and
  against per match, clean-sheet rate. (FPL's own strength ratings are 0
  in 2026-27, see PLAN.md.)
- Match context: home/away, matches in this gameweek (2 = double gameweek).

Price is deliberately NOT a feature (PLAN.md "Modelling decisions").

Run from the project folder:  uv run python -m fpl_copilot.features
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import pandas as pd

from fpl_copilot.config import settings

log = logging.getLogger(__name__)

PLAYER_WINDOWS = (5, 10)  # gameweeks; 5 = recent form, 10 = steadier level
TEAM_WINDOW = 10  # team strength moves slowly, so a longer window
# Volume columns also kept for the last gameweek alone (window `w1`).
LAST_GW = {"minutes": "minutes", "played_60": "played_60"}

# DefCon points need this many defensive actions in one match (2025-26 rules):
# defenders 10 CBIT, midfielders and forwards 12 CBIRT. Goalkeepers can't earn them.
DEFCON_THRESHOLD = {"DEF": 10, "MID": 12, "FWD": 12}

# Columns averaged per match in the window (feature name -> column in `base`).
PER_MATCH = {
    "minutes": "minutes",
    "played": "played",
    "played_60": "played_60",
    "points": "total_points",
}
# Columns turned into a rate per 90 minutes played in the window.
PER_90 = {
    "goals": "goals_scored",
    "assists": "assists",
    "xg": "expected_goals",
    "xa": "expected_assists",
    "threat": "threat",
    "creativity": "creativity",
    "bonus": "bonus",
    "bps": "bps",
    "saves": "saves",
    "conceded": "goals_conceded",
    "defcon_actions": "defensive_contribution",
}
# Columns averaged over the window's matches with 60+ minutes only.
PER_60_MATCH = {
    "defcon_hit": "defcon_hit",
    "clean_sheet": "clean_sheets",  # FPL only awards a clean sheet after 60+ minutes
}

# What the models predict, one column per scoring component (see PLAN.md Phase 2).
TARGETS = {
    "y_minutes": "minutes",
    "y_played": "played",
    "y_played_60": "played_60",
    "y_goals": "goals_scored",
    "y_assists": "assists",
    "y_clean_sheet": "clean_sheets",
    "y_conceded": "goals_conceded",  # while the player was on the pitch
    # The team's goals conceded in the whole match, for the per-team clean
    # sheet model (y_conceded misses goals scored before/after a player's minutes).
    "y_team_conceded": "opponent_score",
    "y_saves": "saves",
    "y_bonus": "bonus",
    "y_defcon_hit": "defcon_hit",
    "y_points": "total_points",
}

IDENTITY = [
    "season", "code", "fixture", "gw", "gw_index", "kickoff_time", "element",
    "web_name", "position", "team", "opponent",
]  # fmt: skip
KEY = ["season", "code", "fixture"]


# ---------------------------------------------------------------------------
# SQL builders: plain functions that return text, so they're easy to read and test
# ---------------------------------------------------------------------------


def player_window_columns(n: int) -> list[str]:
    """SELECT expressions for one player window of `n` gameweeks (window name `w{n}`)."""
    w = f"w{n}"
    minutes = f"SUM(minutes) OVER {w}"
    cols = [f"COUNT(*) OVER {w} AS x_l{n}_matches"]
    cols += [f"AVG({src}) OVER {w} AS x_l{n}_{name}" for name, src in PER_MATCH.items()]
    cols += [
        f"CASE WHEN {minutes} >= 90 THEN 90.0 * SUM({src}) OVER {w} / {minutes} END "
        f"AS x_l{n}_{name}_p90"
        for name, src in PER_90.items()
    ]
    cols += [
        f"SUM(CASE WHEN played_60 = 1 THEN {src} END) OVER {w} "
        f"/ NULLIF(SUM(played_60) OVER {w}, 0) AS x_l{n}_{name}_rate"
        for name, src in PER_60_MATCH.items()
    ]
    return cols


def last_gameweek_columns() -> list[str]:
    """SELECT expressions for the gameweek just before this one (window `w1`)."""
    cols = ["COUNT(*) OVER w1 AS x_l1_matches"]
    cols += [f"AVG({src}) OVER w1 AS x_l1_{name}" for name, src in LAST_GW.items()]
    return cols


def window_clause(partition: str, n: int, name: str) -> str:
    """A named window covering the `n` gameweeks before the current one."""
    return (
        f"{name} AS (PARTITION BY {partition} ORDER BY gw_index "
        f"RANGE BETWEEN {n} PRECEDING AND 1 PRECEDING)"
    )


def features_sql(source: str = "all_gw") -> str:
    """The whole feature query, reading the per-match table or view `source`."""
    defcon_case = " ".join(
        f"WHEN position = '{pos}' THEN CAST(defensive_contribution >= {n} AS INTEGER)"
        for pos, n in DEFCON_THRESHOLD.items()
    )
    player_cols = ",\n        ".join(
        [*last_gameweek_columns(), *(c for n in PLAYER_WINDOWS for c in player_window_columns(n))]
    )
    player_windows = ", ".join(window_clause("code", n, f"w{n}") for n in (1, *PLAYER_WINDOWS))
    team_stats = ["gf", "ga", "xg_for", "xg_against", "clean_sheet"]
    team_cols = ", ".join(f"AVG({s}) OVER wt AS {s}" for s in team_stats)
    side_cols = ",\n        ".join(
        f"{side}.{s} AS x_{side}_{s}" for side in ("team", "opp") for s in team_stats
    )
    targets = ",\n        ".join(f"b.{src} AS {name}" for name, src in TARGETS.items())
    identity = ", ".join(f"b.{c}" for c in IDENTITY)

    return f"""
    WITH base AS (
        -- One row per player per match, plus a few derived columns.
        SELECT *,
            season_start * 38 + gw AS gw_index,
            CAST(minutes > 0 AS INTEGER) AS played,
            CAST(minutes >= 60 AS INTEGER) AS played_60,
            CASE {defcon_case} END AS defcon_hit
        FROM {source}
    ),
    player_form AS (
        SELECT season, code, fixture,
        COUNT(*) OVER (PARTITION BY season, code, gw) AS x_matches_in_gw,
        {player_cols}
        FROM base
        WINDOW {player_windows}
    ),
    team_match AS (
        -- One row per team per match: goals and xG for (xG summed over its players).
        SELECT season, fixture, team, ANY_VALUE(opponent) AS opponent,
            ANY_VALUE(gw_index) AS gw_index,
            ANY_VALUE(team_score) AS gf, ANY_VALUE(opponent_score) AS ga,
            SUM(expected_goals) AS xg_for
        FROM base
        GROUP BY season, fixture, team
    ),
    team_match_both AS (
        -- Add the opponent's view: their xG for is our xG against.
        SELECT t.*, o.xg_for AS xg_against, CAST(t.ga = 0 AS INTEGER) AS clean_sheet
        FROM team_match t
        LEFT JOIN team_match o
            ON o.season = t.season AND o.fixture = t.fixture AND o.team = t.opponent
    ),
    team_form AS (
        SELECT season, fixture, team, {team_cols}
        FROM team_match_both
        WINDOW {window_clause("team", TEAM_WINDOW, "wt")}
    )
    SELECT {identity},
        b.was_home AS x_was_home,
        p.* EXCLUDE (season, code, fixture),
        {side_cols},
        {targets}
    FROM base b
    JOIN player_form p USING (season, code, fixture)
    LEFT JOIN team_form team
        ON team.season = b.season AND team.fixture = b.fixture AND team.team = b.team
    LEFT JOIN team_form opp
        ON opp.season = b.season AND opp.fixture = b.fixture AND opp.team = b.opponent
    ORDER BY b.gw_index, b.code, b.kickoff_time
    """


# ---------------------------------------------------------------------------
# Checks and the whole job
# ---------------------------------------------------------------------------


def validate_features(df: pd.DataFrame) -> None:
    """Stop with a clear message if the feature table breaks its contract.

    Raises:
        ValueError: on duplicate keys, a missing target, or a feature that
            is impossible (a share outside 0-1, negative minutes).
    """
    problems = []
    if df.duplicated(KEY).any():
        problems.append(f"{int(df.duplicated(KEY).sum())} duplicate {KEY} rows")
    for col in ["y_minutes", "y_points"]:
        if df[col].isna().any():
            problems.append(f"{col} has missing values")
    shares = [c for c in df.columns if c.endswith(("_played", "_played_60", "_rate"))]
    for col in shares:
        if not df[col].dropna().between(0, 1).all():
            problems.append(f"{col} outside 0-1")
    minutes = [c for c in df.columns if c.startswith("x_") and c.endswith("_minutes")]
    for col in minutes:
        if (df[col].dropna() < 0).any():
            problems.append(f"{col} is negative")
    if problems:
        raise ValueError("feature table failed checks: " + "; ".join(problems))


def build_features(con: duckdb.DuckDBPyConnection, source: str = "all_gw") -> pd.DataFrame:
    """Compute the feature table from `source`, check it, and save it as `features`.

    Args:
        con: open DuckDB connection.
        source: per-match table or view with the history.py columns.

    Returns:
        The feature table (also saved in the database).
    """
    df = con.execute(features_sql(source)).df()
    validate_features(df)
    con.register("incoming", df)
    con.execute("CREATE OR REPLACE TABLE features AS SELECT * FROM incoming")
    con.unregister("incoming")
    return df


def run_features(db_path: Path | None = None) -> pd.DataFrame:
    """Open the project database, rebuild `features`, and close it again."""
    with duckdb.connect(str(db_path or settings.db_path)) as con:
        return build_features(con)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    table = run_features()
    n_features = sum(c.startswith("x_") for c in table.columns)
    print(
        f"features: {len(table):,} rows, {n_features} features, "
        f"{table['season'].nunique()} seasons -> {settings.db_path}"
    )
