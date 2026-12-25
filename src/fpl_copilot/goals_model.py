"""The goals model: how many goals a player is expected to score in a match.

Goals are split into two questions, the same way the minutes model is:

    expected goals = P(plays) x E[goals | plays]

- P(plays) comes from the minutes model.
- E[goals | plays] is learned here, only from rows where the player played.

Why split it? A player who is dropped scores 0 for a reason that has
nothing to do with how good a finisher he is. Kept apart, the two parts
can be read and checked on their own. In Phase 3 team news ("doubtful",
"injured") can also change P(plays) without retraining the goals part.

Goals are small counts (0, 1, sometimes 2 or 3), so both models use a
Poisson loss: it predicts an average rate, never a negative one, and is
the textbook choice for counts.

Candidates, compared on the validation rounds (see evaluation.py):
- baseline: goals per match over the last 5 gameweeks (all matches, played
  or not), so it already includes how often the player plays;
- Poisson regression: one weight per feature, simple and readable;
- gradient boosting (HistGradientBoosting, Poisson loss): more flexible.

Chosen (2026-12-25): Poisson regression. It ties with boosting on both
validation rounds (rank 0.21-0.22 vs 0.20-0.22, deviance 0.18 for both),
and when two models tie, the simpler, readable one wins. Boosting stays in
the report as a check.

xG and xA exist only from 2022-23. Earlier rows have them empty: boosting
handles empty values itself; the regression fills them with the training
median and gets a "was empty" flag column, so it can tell the difference.

Run `uv run python -m fpl_copilot.goals_model` for the validation report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fpl_copilot import minutes_model
from fpl_copilot.evaluation import VALIDATION_ROUNDS, Round, load_features, rank_score, split

SEED = 42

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
CATEGORICAL = ["position"]

TARGET = "y_goals"
COLUMNS = sorted(set(minutes_model.COLUMNS) | {*ATTACK, *TEAM, TARGET})


def _regressor(kind: str) -> Pipeline:
    """One pipeline predicting E[goals | plays], of the given kind."""
    if kind == "poisson":
        numeric = Pipeline(
            [
                ("fill", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]
        )
        # alpha: a small penalty on the weights, which keeps them steady
        # when features move together (xG and goals per 90, l5 and l10).
        model = PoissonRegressor(alpha=1e-4, max_iter=1000)
    elif kind == "hgb":
        numeric = "passthrough"
        model = HistGradientBoostingRegressor(loss="poisson", random_state=SEED)
    else:
        raise ValueError(f"unknown model kind: {kind}")
    columns = ColumnTransformer(
        [
            ("num", numeric, NUMERIC),
            ("pos", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return Pipeline([("columns", columns), ("model", model)])


class GoalsModel:
    """E[goals | plays], learned from the rows where the player played."""

    def __init__(self, kind: str = "poisson") -> None:
        self.kind = kind
        self.pipeline = _regressor(kind)

    def fit(self, train: pd.DataFrame) -> GoalsModel:
        """Fit on the training rows (already `minutes_model.prepare`d)."""
        played = train[train["y_played"] == 1]
        self.pipeline.fit(played[NUMERIC + CATEGORICAL], played[TARGET])
        return self

    def predict_if_plays(self, rows: pd.DataFrame) -> np.ndarray:
        """E[goals | plays], one value per row."""
        return self.pipeline.predict(rows[NUMERIC + CATEGORICAL])


def expected_goals(p_play: pd.Series | np.ndarray, if_plays: np.ndarray) -> np.ndarray:
    """Combine the two parts: P(plays) x E[goals | plays]."""
    return np.asarray(p_play) * np.asarray(if_plays)


def baseline_predict(rows: pd.DataFrame) -> np.ndarray:
    """Goals per match over the last 5 gameweeks; 0 when there is no history.

    goals per 90 x average minutes per match / 90 = goals per match. Under
    90 minutes the rate is empty, and so few minutes mean ~0 goals anyway.
    """
    per_match = rows["x_l5_goals_p90"] * rows["x_l5_minutes"] / 90
    return per_match.fillna(0).to_numpy()


def score(rows: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    """How good the expected goals are, over every check row.

    - Poisson deviance: the natural error for counts; lower is better.
      Predictions are floored at 0.001 for it, because a forecast of exactly
      0 for a player who then scores counts as infinitely wrong.
    - RMSE: squared error; the average outcome minimises it, so it rewards
      honest expectations, which is what expected points need.
    - MAE, for reference only: the median (0 goals for nearly everyone)
      minimises it, so it flatters forecasts that are too low.
    - Ratio: total predicted / total actual goals. 1.0 means the model
      expects as many goals as there were.
    - Rank: the plan's Spearman score within (gameweek, position).
    """
    y = rows[TARGET].to_numpy()
    gap = y - pred
    return {
        "deviance": mean_poisson_deviance(y, np.maximum(pred, 1e-3)),
        "rmse": float(np.sqrt((gap**2).mean())),
        "mae": float(np.abs(gap).mean()),
        "ratio": float(pred.sum() / y.sum()),
        "rank": rank_score(rows, pd.Series(pred, index=rows.index), TARGET),
    }


def rank_by_position(rows: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    """The rank score for each position separately."""
    s = pd.Series(pred, index=rows.index)
    return {
        pos: rank_score(rows[rows["position"] == pos], s, TARGET) for pos in ("DEF", "MID", "FWD")
    }


def candidates(train: pd.DataFrame, check: pd.DataFrame) -> dict[str, np.ndarray]:
    """Expected goals on the check rows from the baseline and both models.

    The models use P(plays) from the gradient-boosting minutes model, the
    best one there, fitted on the same training seasons.
    """
    p_play = minutes_model.MinutesModel("hgb").fit(train).predict(check)["p_play"]
    out = {"baseline": baseline_predict(check)}
    for kind in ("poisson", "hgb"):
        if_plays = GoalsModel(kind).fit(train).predict_if_plays(check)
        out[kind] = expected_goals(p_play, if_plays)
    return out


def validate(df: pd.DataFrame, rounds: tuple[Round, ...] = VALIDATION_ROUNDS) -> pd.DataFrame:
    """Score every candidate on each round; one row per (round, model)."""
    results = []
    for rnd in rounds:
        train, check = split(df, rnd)
        for name, pred in candidates(train, check).items():
            results.append(
                {
                    "check": rnd.check,
                    "model": name,
                    **score(check, pred),
                    **{f"rank_{k}": v for k, v in rank_by_position(check, pred).items()},
                }
            )
    return pd.DataFrame(results)


def main() -> None:
    """Print the validation report."""
    df = minutes_model.prepare(load_features(COLUMNS))
    pd.set_option("display.width", 160)
    print(validate(df).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
