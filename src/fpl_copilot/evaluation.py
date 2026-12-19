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
