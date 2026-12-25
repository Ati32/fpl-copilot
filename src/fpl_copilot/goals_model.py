"""The goals model: how many goals a player is expected to score in a match.

    expected goals = P(plays) x E[goals | plays]

The machinery (the split into two questions, the Poisson loss, the
baseline and the scores) is shared with the other count components and
lives in count_model.py. This file says what goals are predicted from.

Chosen (2026-12-25): Poisson regression. It ties with boosting on both
validation rounds (rank 0.21-0.22 vs 0.20-0.22, deviance 0.18 for both),
and when two models tie, the simpler, readable one wins. Boosting stays in
the report as a check. Dropping xG/xA changes the scores only in the third
decimal (threat/creativity and recent goals carry the same signal); they
stay in, as decided.

Run `uv run python -m fpl_copilot.goals_model` for the validation report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fpl_copilot import count_model, minutes_model
from fpl_copilot.evaluation import load_features

# The player's attacking output per 90 minutes, over the last 5 and 10
# gameweeks. Empty under 90 minutes (see features.py); xG/xA also before 2022-23.
ATTACK = [
    f"x_l{n}_{stat}_p90"
    for n in (5, 10)
    for stat in ("goals", "xg", "assists", "xa", "threat", "creativity")
]
# Team and opponent: a striker at a high-scoring team facing a leaky defence
# should score more. All averages per match over the last 10 gameweeks.
TEAM = [
    "x_team_gf", "x_team_xg_for",
    "x_opp_ga", "x_opp_xg_against", "x_opp_clean_sheet",
]  # fmt: skip
# How much he plays also shapes goals *given* he plays: a regular starter
# gets 90 minutes, a super-sub 20.
NUMERIC = [*minutes_model.VOLUME, "x_new_player", "x_was_home", *ATTACK, *TEAM]

TARGET = "y_goals"
SPEC = count_model.Spec(target=TARGET, numeric=tuple(NUMERIC), baseline_p90="x_l5_goals_p90")
COLUMNS = SPEC.columns


class GoalsModel(count_model.CountModel):
    """E[goals | plays], learned from the rows where the player played."""

    def __init__(self, kind: str = "poisson") -> None:
        super().__init__(SPEC, kind)


expected_goals = count_model.expected_count


def baseline_predict(rows: pd.DataFrame) -> np.ndarray:
    """Goals per match over the last 5 gameweeks; 0 when there is no history."""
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
