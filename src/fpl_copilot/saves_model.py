"""The saves model: how many saves a goalkeeper is expected to make in a match.

    expected saves = P(plays) x E[saves | plays]

Goalkeepers only. The machinery is shared with goals and assists
(count_model.py). FPL gives 1 point per 3 saves, so the points are not
expected saves / 3: one save is worth nothing. `expected_save_points`
sums the Poisson chances of 3, 6, 9... saves (count_model.expected_floor_div).

Features: a keeper makes saves when his team gets shot at, so what matters
is the opponent's attack (goals and xG for) and his own team's defence
(goals and xG against), plus his own recent saves and goals conceded per 90.
Saves per 90 alone would reward a busy keeper behind a bad defence, which is
right: those keepers do make more saves.

Chosen (2026-12-25): Poisson regression, as for goals and assists. Better
than boosting in 2023-24 (deviance 0.87 vs 0.91, rank 0.50 vs 0.46) and
level in 2024-25 (rank 0.50 vs 0.49); the baseline ranks 0.36-0.44. Save
points come out right too (predicted / actual 0.99 and 1.06), so the
Poisson shape that `expected_save_points` relies on holds.

Run `uv run python -m fpl_copilot.saves_model` for the validation report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fpl_copilot import count_model, minutes_model
from fpl_copilot.evaluation import VALIDATION_ROUNDS, load_features, split

KEEPER = [f"x_l{n}_{stat}_p90" for n in (5, 10) for stat in ("saves", "conceded")]
TEAM = [
    "x_team_ga", "x_team_xg_against", "x_team_clean_sheet",
    "x_opp_gf", "x_opp_xg_for",
]  # fmt: skip
NUMERIC = [*minutes_model.VOLUME, "x_new_player", "x_was_home", *KEEPER, *TEAM]

TARGET = "y_saves"
SPEC = count_model.Spec(
    target=TARGET,
    numeric=tuple(NUMERIC),
    baseline_p90="x_l5_saves_p90",
    positions=("GK",),
    rank_positions=("GK",),
)
COLUMNS = SPEC.columns
SAVES_PER_POINT = 3


class SavesModel(count_model.CountModel):
    """E[saves | plays] for goalkeepers, learned from the matches they played."""

    def __init__(self, kind: str = "poisson") -> None:
        super().__init__(SPEC, kind)


def expected_save_points(p_play: np.ndarray, if_plays: np.ndarray) -> np.ndarray:
    """P(plays) x E[floor(saves / 3) | plays], assuming saves are Poisson."""
    return np.asarray(p_play) * count_model.expected_floor_div(if_plays, SAVES_PER_POINT)


def baseline_predict(rows: pd.DataFrame) -> np.ndarray:
    """Saves per match over the last 5 gameweeks; 0 when there is no history."""
    return count_model.baseline_predict(SPEC, rows)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Score the baseline and both model kinds on each validation round."""
    return count_model.validate(SPEC, df)


def save_points_check(df: pd.DataFrame) -> pd.DataFrame:
    """Predicted vs actual save points (floor(saves / 3)) per round and model.

    This tests the Poisson assumption itself: if saves were more spread out
    than Poisson allows, expected save points would come out wrong even
    with the right average.
    """
    results = []
    for rnd in VALIDATION_ROUNDS:
        train, check = split(df[df["position"] == "GK"], rnd)
        p_play = minutes_model.MinutesModel("hgb").fit(train).predict(check)["p_play"]
        actual = (check[TARGET] // SAVES_PER_POINT).to_numpy()
        for kind in count_model.KINDS:
            if_plays = SavesModel(kind).fit(train).predict_if_plays(check)
            pred = expected_save_points(p_play, if_plays)
            results.append(
                {
                    "check": rnd.check,
                    "model": kind,
                    "points_ratio": float(pred.sum() / actual.sum()),
                    "points_rmse": float(np.sqrt(((actual - pred) ** 2).mean())),
                }
            )
    return pd.DataFrame(results)


def main() -> None:
    """Print the validation report and the save-points check."""
    df = minutes_model.prepare(load_features(COLUMNS))
    pd.set_option("display.width", 160)
    print(validate(df).round(4).to_string(index=False))
    print("\nSave points (floor(saves / 3)), predicted vs actual:")
    print(save_points_check(df).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
