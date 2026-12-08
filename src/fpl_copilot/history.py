"""Load past FPL seasons (2016-17 onwards) from the vaastav GitHub repo into DuckDB.

Why: the FPL API only gives season totals for past years. The community repo
github.com/vaastav/Fantasy-Premier-League keeps one row per player per match
for every season, which is what the points models train on (see PLAN.md,
"Data sources" and "Modelling decisions").

What gets loaded, per season:
    gws/merged_gw.csv   one row per player per match (the stats)
    players_raw.csv     one row per player: stable `code`, position, team, name
    master_team_list.csv (repo root)  team id -> team name, up to 2023-24
    teams.csv           team id -> name, for seasons the master list lacks

Result: one DuckDB table, `history_gw`, with the same columns for every
season. A column a season didn't record (e.g. xG before 2022-23) is empty
(NULL) for that season. The table's key is (season, code, fixture).

Design choices, in plain words:
- Downloaded files are kept in data/raw/vaastav/. Finished seasons never
  change, so a re-run reads them from disk instead of downloading again.
- `code` (FPL's stable player ID) is the key across seasons; `element` is
  the per-season ID and is kept only for reference.
- Position always comes from players_raw (FPL positions don't change during
  a season). Team comes from the weekly file when it has one (2020-21 on).
  Before that it is worked out from the match itself (`fixture_team_ids`):
  the home side is whoever the away players faced, and the other way round.
  players_raw's team can't be used: it is the team at season END, so a
  player who moved in January would be put in his new club for matches he
  played for the old one. That created fake team-matches (found in the
  Phase 1 review, 2026-12-08).
- Assistant-manager rows (2024-25 "position 5") are dropped: not players.
- Defensive stats from 2016-17 to 2018-19 are kept as they are, but the
  DefCon model trains on 2025-26 onwards only (decision 2026-11-29).

Run from the project folder:  uv run python -m fpl_copilot.history
"""

from __future__ import annotations

import io
import logging
from collections.abc import Callable
from pathlib import Path

import duckdb
import pandas as pd

from fpl_copilot.config import settings
from fpl_copilot.features import build_features
from fpl_copilot.fpl_api import get_text
from fpl_copilot.ingest import replace_table

log = logging.getLogger(__name__)

REPO_URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/"

# Finished seasons only. The current season comes from the FPL API instead.
HISTORY_SEASONS = [f"{year}-{(year + 1) % 100:02d}" for year in range(2016, 2026)]

# players_raw `element_type` -> position. 5 = assistant manager (2024-25 chip).
POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

# Whole-number stats: stored as nullable integers (Int64), so a season that
# didn't record a stat gets NULL rather than a misleading 0.
INT_STATS = [
    "minutes", "starts", "total_points", "goals_scored", "assists", "clean_sheets",
    "goals_conceded", "own_goals", "penalties_saved", "penalties_missed", "yellow_cards",
    "red_cards", "saves", "bonus", "bps", "tackles", "clearances_blocks_interceptions",
    "recoveries", "defensive_contribution", "selected", "transfers_in", "transfers_out",
    "transfers_balance",
]  # fmt: skip
# Decimal stats (Float64). `xP` is renamed to `xp` in the output.
FLOAT_STATS = [
    "influence", "creativity", "threat", "ict_index", "expected_goals", "expected_assists",
    "expected_goal_involvements", "expected_goals_conceded", "xP",
]  # fmt: skip

# Final column order of `history_gw`.
OUTPUT_COLUMNS = [
    "season", "season_start", "gw", "fixture", "kickoff_time",
    "code", "element", "player_name", "web_name", "position", "team", "opponent",
    "was_home", "team_score", "opponent_score",
    "minutes", "starts", "total_points", "goals_scored", "assists", "clean_sheets",
    "goals_conceded", "own_goals", "penalties_saved", "penalties_missed", "yellow_cards",
    "red_cards", "saves", "bonus", "bps",
    "influence", "creativity", "threat", "ict_index",
    "expected_goals", "expected_assists", "expected_goal_involvements",
    "expected_goals_conceded", "xp",
    "tackles", "clearances_blocks_interceptions", "recoveries", "defensive_contribution",
    "price", "selected", "transfers_in", "transfers_out", "transfers_balance",
]  # fmt: skip

KEY = ["season", "code", "fixture"]


# ---------------------------------------------------------------------------
# Pure helpers: no network, no database (tested in tests/test_history.py)
# ---------------------------------------------------------------------------


def season_start_year(season: str) -> int:
    """Turn a season label into its starting year: '2025-26' -> 2025.

    Raises:
        ValueError: If the label isn't shaped like 'YYYY-YY'.
    """
    if len(season) != 7 or season[4] != "-" or not season[:4].isdigit():
        raise ValueError(f"bad season label: {season!r} (expected e.g. '2025-26')")
    return int(season[:4])


def normalise_gameweeks(gw: pd.Series, season: str) -> pd.Series:
    """Fix gameweek numbering quirks so every season runs 1-38.

    2019-20: after the COVID break, FPL numbered the remaining rounds 39-47
    instead of 30-38. We shift them back by 9.
    """
    if season == "2019-20":
        return gw.where(gw < 39, gw - 9)
    return gw


def drop_duplicate_appearances(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per (player, fixture).

    Two kinds of duplicates exist in the source:
    - exact copies of a row (a few in 2025-26), and
    - a postponed match listed twice (2019-20): once as a 0-minute
      placeholder in the original gameweek and once in the gameweek it
      was actually played. We keep the later one, which holds the real stats.

    Expects columns `element`, `fixture` and `gw`.
    """
    return (
        df.sort_values(["element", "fixture", "gw"])
        .drop_duplicates(["element", "fixture"], keep="last")
        .reset_index(drop=True)
    )


def fixture_team_ids(df: pd.DataFrame) -> pd.Series:
    """Each row's own team ID, read from the fixture rather than from players_raw.

    In one fixture the away players all list the home team as `opponent_team`,
    and the home players list the away team. So a home player's team is the
    away players' opponent, and vice versa. The most common value is used,
    in case of a stray bad row.

    Expects columns `fixture`, `was_home` (bool) and `opponent_team`.

    Returns:
        Team IDs aligned with `df`. NULL where the fixture has no rows for
        the other side (then the caller falls back to players_raw).
    """
    sides = (
        df.groupby(["fixture", "was_home"])["opponent_team"]
        .agg(lambda s: s.mode().iloc[0])
        .unstack("was_home")
    )
    home_team = sides.get(False)  # what the away players faced = the home team
    away_team = sides.get(True)
    home_ids = df["fixture"].map(home_team) if home_team is not None else pd.NA
    away_ids = df["fixture"].map(away_team) if away_team is not None else pd.NA
    return pd.Series(
        pd.Series(home_ids, index=df.index).where(df["was_home"], away_ids),
        index=df.index,
        dtype="Int64",
    )


def clean_season(
    gw: pd.DataFrame, players_raw: pd.DataFrame, team_names: pd.DataFrame, season: str
) -> pd.DataFrame:
    """Turn one season's raw files into rows in the common `history_gw` shape.

    Args:
        gw: merged_gw.csv for the season (one row per player per match).
        players_raw: players_raw.csv (needs id, code, element_type, team,
            first_name, second_name, web_name).
        team_names: master_team_list.csv (season, team, team_name), all seasons.
        season: e.g. "2019-20".

    Returns:
        A DataFrame with exactly OUTPUT_COLUMNS. Stats the season didn't
        record are NULL.
    """
    df = gw.rename(columns={"GW": "gw"}).copy()
    df["gw"] = normalise_gameweeks(df["gw"].astype(int), season)
    df = drop_duplicate_appearances(df)

    # Player facts from players_raw: stable code, position, end-of-season team, clean name.
    players = players_raw[
        ["id", "code", "element_type", "team", "first_name", "second_name", "web_name"]
    ].rename(columns={"id": "element", "team": "raw_team_id"})
    # validate= makes pandas raise if players_raw had duplicate ids (would duplicate rows).
    df = df.merge(players, on="element", how="left", validate="many_to_one")
    df = df[df["element_type"].isin(POSITIONS)]  # drops assistant managers
    df["position"] = df["element_type"].map(POSITIONS)
    df["player_name"] = df["first_name"].str.cat(df["second_name"], sep=" ")

    # Team names: the weekly file has them from 2020-21; before that, read the
    # team from the fixture (see fixture_team_ids) and map ids to names.
    home = df["was_home"].astype(bool)
    df["was_home"] = home
    names = team_names.loc[team_names["season"] == season].set_index("team")["team_name"]
    if "team" not in df:
        team_id = fixture_team_ids(df).fillna(df["raw_team_id"])
        df["team"] = team_id.map(names)
    df["opponent"] = df["opponent_team"].map(names)

    # Score from the player's point of view.
    df["team_score"] = df["team_h_score"].where(home, df["team_a_score"])
    df["opponent_score"] = df["team_a_score"].where(home, df["team_h_score"])

    df["season"] = season
    df["season_start"] = season_start_year(season)
    df["kickoff_time"] = pd.to_datetime(df["kickoff_time"], utc=True)
    df["price"] = df["value"] / 10  # API stores £ in tenths of a million

    # Same columns for every season; missing stats become NULL.
    for col in INT_STATS:
        values = df[col] if col in df else pd.Series(pd.NA, index=df.index)
        df[col] = pd.to_numeric(values, errors="coerce").astype("Int64")
    for col in FLOAT_STATS:
        values = df[col] if col in df else pd.Series(pd.NA, index=df.index)
        df[col] = pd.to_numeric(values, errors="coerce").astype("Float64")
    df = df.rename(columns={"xP": "xp"})
    for col in ["gw", "fixture", "code", "element", "team_score", "opponent_score"]:
        df[col] = df[col].astype("Int64")

    return df[OUTPUT_COLUMNS].reset_index(drop=True)


def validate_history(df: pd.DataFrame) -> None:
    """Check the data contract of `history_gw`; raise if it's broken.

    Contract: key (season, code, fixture) is unique; key, gw, position,
    team and minutes are never empty; gameweeks run 1-38; minutes 0-120.

    Raises:
        ValueError: listing every broken rule.
    """
    problems = []
    if df.duplicated(KEY).any():
        problems.append(f"{int(df.duplicated(KEY).sum())} duplicate (season, code, fixture) rows")
    for col in [*KEY, "gw", "position", "team", "opponent", "minutes"]:
        n_null = int(df[col].isna().sum())
        if n_null:
            problems.append(f"{n_null} empty values in {col}")
    if not df["gw"].dropna().between(1, 38).all():
        problems.append("gameweek outside 1-38")
    if not df["minutes"].dropna().between(0, 120).all():
        problems.append("minutes outside 0-120")
    if problems:
        raise ValueError("history_gw failed validation: " + "; ".join(problems))


# ---------------------------------------------------------------------------
# Downloading (with a local cache) and the whole job
# ---------------------------------------------------------------------------


def read_cached_csv(
    relative_path: str, cache_dir: Path, download: Callable[[str], str] | None = None
) -> pd.DataFrame:
    """Return a repo CSV as a DataFrame, downloading it only if not cached yet.

    Args:
        relative_path: Path inside the repo's data/ folder, e.g. "2019-20/players_raw.csv".
        cache_dir: Local folder that mirrors the repo's data/ folder.
        download: Function url -> text. Defaults to `get_text` with latin-1;
            tests pass a fake one so no internet is needed.
    """
    local = cache_dir / relative_path
    if not local.exists():
        fetch = download or (lambda url: get_text(url, encoding="latin-1"))
        log.info("Downloading %s", relative_path)
        text = fetch(REPO_URL + relative_path)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(text, encoding="utf-8")
    return pd.read_csv(io.StringIO(local.read_text(encoding="utf-8")), low_memory=False)


def load_history(
    seasons: list[str] | None = None,
    db_path: Path | None = None,
    cache_dir: Path | None = None,
    download: Callable[[str], str] | None = None,
) -> pd.DataFrame:
    """Download (or read cached) seasons, clean them, validate, and save `history_gw`.

    Args:
        seasons: Season labels to load. Defaults to HISTORY_SEASONS.
        db_path: DuckDB file. Defaults to `settings.db_path`.
        cache_dir: Where raw CSVs are kept. Defaults to data/raw/vaastav.
        download: Optional fake downloader for tests.

    Returns:
        The combined table that was written.
    """
    seasons = seasons or HISTORY_SEASONS
    db_path = db_path or settings.db_path
    cache_dir = cache_dir or settings.root / "data" / "raw" / "vaastav"

    team_names = read_cached_csv("master_team_list.csv", cache_dir, download)
    frames = []
    for season in seasons:
        gw = read_cached_csv(f"{season}/gws/merged_gw.csv", cache_dir, download)
        players_raw = read_cached_csv(f"{season}/players_raw.csv", cache_dir, download)
        if season not in set(team_names["season"]):
            # master_team_list.csv stops at 2023-24; later seasons have their own teams.csv.
            teams = read_cached_csv(f"{season}/teams.csv", cache_dir, download)
            extra = teams.rename(columns={"id": "team", "name": "team_name"})[["team", "team_name"]]
            team_names = pd.concat([team_names, extra.assign(season=season)], ignore_index=True)
        frames.append(clean_season(gw, players_raw, team_names, season))
        log.info("%s: %s rows", season, len(frames[-1]))

    history = pd.concat(frames, ignore_index=True)
    validate_history(history)  # stop before writing if the contract is broken

    db_path.parent.mkdir(parents=True, exist_ok=True)
    # Table, view and feature table together: all of it is saved, or none of it.
    with duckdb.connect(str(db_path)) as con:
        con.begin()
        replace_table(con, "history_gw", history)
        refresh_all_gw_view(con)
        build_features(con)  # features depend on history, so rebuild them too
        con.commit()
    return history


def refresh_all_gw_view(con: duckdb.DuckDBPyConnection) -> None:
    """(Re)create the view `all_gw`: past seasons and the current season stacked.

    A view is a saved query, not a copy of the data, so it is always up to
    date with both tables. Models and features read from `all_gw`.
    Only the tables that exist so far are included.
    """
    query = "SELECT table_name FROM information_schema.tables"
    existing = {row[0] for row in con.execute(query).fetchall()}
    parts = [f"SELECT * FROM {t}" for t in ("history_gw", "current_gw") if t in existing]
    if parts:
        # BY NAME matches columns by name, not position, so column order can't mix them up.
        con.execute("CREATE OR REPLACE VIEW all_gw AS " + " UNION ALL BY NAME ".join(parts))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    table = load_history()
    n_seasons = table["season"].nunique()
    print(f"history_gw: {len(table):,} rows, {n_seasons} seasons -> {settings.db_path}")
