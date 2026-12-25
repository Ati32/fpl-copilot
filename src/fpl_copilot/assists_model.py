"""The assists model: how many FPL assists a player is expected to make in a match.

    expected assists = P(plays) x E[assists | plays]

The machinery is shared with the goals model (count_model.py). Assists are
FPL assists, which also count e.g. winning a penalty or a shot that is
saved and then turned in; the target is whatever FPL awarded.

Features: the same attacking per-90 rates and team/opponent strength as
goals. For assists, creativity and xA should matter most, but goals and xG
per 90 stay in: a player who gets on the ball in the box makes both. A
team that scores a lot has more goals to assist, and a leaky opponent
concedes more.

Chosen (2026-12-25): Poisson regression. It ties with boosting on both
validation rounds (rank 0.18-0.19 vs 0.17-0.19, deviance 0.18 for both)
and is slightly better for forwards in both; same choice as for goals.

Run `uv run python -m fpl_copilot.assists_model` for the validation report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fpl_copilot import count_model, minutes_model
from fpl_copilot.evaluation import load_features
from fpl_copilot.goals_model import ATTACK, TEAM

NUMERIC = [*minutes_model.VOLUME, "x_new_player", "x_was_home", *ATTACK, *TEAM]

TARGET = "y_assists"
SPEC = count_model.Spec(target=TARGET, numeric=tuple(NUMERIC), baseline_p90="x_l5_assists_p90")
COLUMNS = SPEC.columns


class AssistsModel(count_model.CountModel):
    """E[assists | plays], learned from the rows where the player played."""

    def __init__(self, kind: str = "poisson") -> None:
        super().__init__(SPEC, kind)


def baseline_predict(rows: pd.DataFrame) -> np.ndarray:
    """Assists per match over the last 5 gameweeks; 0 when there is no history."""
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
