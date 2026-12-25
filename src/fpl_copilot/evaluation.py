"""How every Phase 2 model is trained and checked: the agreed season split.

The split is by whole seasons, never shuffled (see PLAN.md, "Phase 2 in
detail"). Each round trains on 2016-17 up to some season and checks on the
next one:

- two validation rounds, used for every choice (features, model, settings);
- one test round, checking 2025-26, opened once at the end of Phase 2.

`split()` refuses the test season unless asked for it explicitly, so it
can't be used by accident while we are still making choices.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import pandas as pd

from fpl_copilot.config import settings

FIRST_SEASON = "2016-17"
TEST_SEASON = "2025-26"


@dataclass(frozen=True)
class Round:
    """One train/check pair: train on FIRST_SEASON..train_until, check on `check`."""

    train_until: str
    check: str


VALIDATION_ROUNDS = (Round("2022-23", "2023-24"), Round("2023-24", "2024-25"))
TEST_ROUND = Round("2024-25", TEST_SEASON)


def load_features(columns: list[str] | None = None) -> pd.DataFrame:
    """Read the `features` table (optionally only some columns) into pandas."""
    cols = ", ".join(columns) if columns else "*"
    with duckdb.connect(str(settings.db_path), read_only=True) as con:
        return con.execute(f"SELECT {cols} FROM features").df()


def split(
    df: pd.DataFrame, rnd: Round, *, allow_test: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, check) rows for one round.

    Season labels like "2023-24" sort in time order as plain strings, so
    simple comparisons pick the right seasons.
    """
    if rnd.check == TEST_SEASON and not allow_test:
        raise ValueError(
            f"{TEST_SEASON} is the test season: it is opened once, at the end of "
            "Phase 2. Pass allow_test=True only for that final check."
        )
    train = df[(df["season"] >= FIRST_SEASON) & (df["season"] <= rnd.train_until)]
    check = df[df["season"] == rnd.check]
    return train, check


def rank_score(rows: pd.DataFrame, predicted: pd.Series, actual: str) -> float:
    """The plan's rank metric: Spearman within each (gameweek, position), averaged.

    Predictions and outcomes are summed per player and gameweek first (a
    double gameweek counts as one pick). Only players who played at least
    once in the last 5 gameweeks count (`x_l5_played` > 0), so easy-to-rank
    non-players don't flatter the score. Groups where every outcome is the
    same (say, no goalkeeper scored) have no ranking to judge and are skipped.
    """
    t = rows[["season", "gw", "code", "position", "x_l5_played", actual]].copy()
    t["pred"] = predicted
    t = t[t["x_l5_played"].fillna(0) > 0]
    per_gw = t.groupby(["season", "gw", "position", "code"], as_index=False)[["pred", actual]].sum()

    def spearman(g: pd.DataFrame) -> float:
        if g[actual].nunique() < 2 or g["pred"].nunique() < 2:
            return float("nan")
        return g["pred"].rank().corr(g[actual].rank())

    scores = per_gw.groupby(["season", "gw", "position"]).apply(spearman, include_groups=False)
    return float(scores.mean())


# DefCon points exist only from 2025-26, so the DefCon model has its own split
# (PLAN.md): train on 2025-26 up to DEFCON_TRAIN_UNTIL_GW, check on the rest of
# that season, and test on 2026-27 (the live season) at the end of Phase 2.
DEFCON_SEASON = "2025-26"
DEFCON_TRAIN_UNTIL_GW = 25


def defcon_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, check) for DefCon: 2025-26 GW1-25 vs GW26-38."""
    season = df[df["season"] == DEFCON_SEASON]
    return (
        season[season["gw"] <= DEFCON_TRAIN_UNTIL_GW],
        season[season["gw"] > DEFCON_TRAIN_UNTIL_GW],
    )
