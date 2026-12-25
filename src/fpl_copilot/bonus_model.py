"""The bonus model: how many bonus points a player is expected to get in a match.

    expected bonus = P(plays) x E[bonus | plays]

FPL gives 3, 2 and 1 bonus points to the three best BPS scores in each
match. Bonus points ARE points, one for one, so only the expected value
matters here (unlike saves, where 1 save is worth nothing). The count
machinery (count_model.py) fits: bonus is a small count (0-3), and a
Poisson loss gives an honest average rate. It is not a true Poisson count
(it can't exceed 3), but the average rate stays far below 3, so it hardly
matters for an expected value.

Features: bonus follows BPS, and BPS follows goals, assists, clean sheets,
saves and defensive actions. So: the player's recent bonus and BPS per 90,
his attacking rates (goals_model.ATTACK), saves and goals conceded per 90
(keepers and defenders), his clean-sheet rate, and team and opponent
strength. DefCon actions per 90 are left out on purpose: they exist only
from 2025-26, so in both validation rounds the column is empty, and a model
trained later (with 2025-26 in it) would differ from the one validated here.

Chosen (2026-12-25): Poisson regression. Better than boosting in both
rounds (rank 0.21 vs 0.19-0.20; deviance 0.389 and 0.409 vs 0.392 and 0.412,
slightly lower each time) and far ahead of the baseline (rank 0.11-0.14, deviance
0.75-0.79). Total bonus predicted is within 1% of the actual total.

Run `uv run python -m fpl_copilot.bonus_model` for the validation report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fpl_copilot import count_model, minutes_model
from fpl_copilot.evaluation import load_features
from fpl_copilot.goals_model import ATTACK

OWN = [
    f"x_l{n}_{stat}"
    for n in (5, 10)
    for stat in (
        "bonus_p90", "bps_p90", "saves_p90", "conceded_p90", "clean_sheet_rate",
    )
]  # fmt: skip
TEAM = [
    f"x_{side}_{stat}"
    for side in ("team", "opp")
    for stat in ("gf", "ga", "xg_for", "xg_against", "clean_sheet")
]
NUMERIC = [*minutes_model.VOLUME, "x_new_player", "x_was_home", *ATTACK, *OWN, *TEAM]

TARGET = "y_bonus"
SPEC = count_model.Spec(
    target=TARGET,
    numeric=tuple(NUMERIC),
    baseline_p90="x_l5_bonus_p90",
    rank_positions=("GK", "DEF", "MID", "FWD"),
)
COLUMNS = SPEC.columns


class BonusModel(count_model.CountModel):
    """E[bonus | plays], learned from the matches the player played."""

    def __init__(self, kind: str = "poisson") -> None:
        super().__init__(SPEC, kind)


def baseline_predict(rows: pd.DataFrame) -> np.ndarray:
    """Bonus per match over the last 5 gameweeks; 0 when there is no history."""
    return count_model.baseline_predict(SPEC, rows)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Score the baseline and both model kinds on each validation round."""
    return count_model.validate(SPEC, df)


def main() -> None:
    """Print the validation report."""
    df = minutes_model.prepare(load_features(COLUMNS))
    pd.set_option("display.width", 160)
    print(validate(df).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
