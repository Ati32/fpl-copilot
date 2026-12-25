"""The minutes model: how likely a player is to play, and to play 60+ minutes.

Every other scoring component depends on this one, so it comes first.
FPL gives 1 appearance point for 1-59 minutes and 2 for 60 or more, so

    expected appearance points = P(plays) + P(60+)

Two questions, two small models:
1. P(plays): trained on every player-match row.
2. P(60+ | plays): trained only on rows where the player did play.
Then P(60+) = P(plays) x P(60+ | plays), which can never exceed P(plays).

Three candidates are compared on the validation rounds (see evaluation.py):
- baseline: share of matches played (and played 60+) in the last 5 gameweeks;
- logistic regression: simple and readable;
- gradient boosting (HistGradientBoosting): more flexible.

We don't use `class_weight="balanced"`: it would push the probabilities away
from the real rates, and expected points need honest probabilities.

Run `uv run python -m fpl_copilot.minutes_model` for the validation report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fpl_copilot.evaluation import VALIDATION_ROUNDS, Round, load_features, split

SEED = 42

# How much the player has been playing. When the window holds no matches at
# all (a new signing, or a promoted team's player), these are empty; we
# fill them with 0 and set `x_new_player`, so the model can learn that
# "no history" is different from "never plays". The last-gameweek columns
# are also empty after a blank gameweek; `x_l1_matches` = 0 tells that apart.
VOLUME = [
    "x_l1_matches", "x_l1_minutes", "x_l1_played_60",
    "x_l5_matches", "x_l5_minutes", "x_l5_played", "x_l5_played_60", "x_l5_points",
    "x_l10_matches", "x_l10_minutes", "x_l10_played", "x_l10_played_60", "x_l10_points",
]  # fmt: skip
# Context: home or away, and how strong the team is (better teams rotate less
# at the back, weaker ones change more). Empty values are filled by the
# pipeline with the training median.
CONTEXT = ["x_was_home", "x_team_gf", "x_team_ga", "x_opp_gf", "x_opp_ga"]
NUMERIC = [*VOLUME, "x_new_player", *CONTEXT]
CATEGORICAL = ["position"]

TARGETS = ["y_played", "y_played_60"]
ID_COLS = ["season", "code", "fixture", "gw", "web_name"]
COLUMNS = [*ID_COLS, *CATEGORICAL, *VOLUME, *CONTEXT, *TARGETS]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add the `x_new_player` flag and fill empty volume features with 0."""
    out = df.copy()
    out["x_new_player"] = (out["x_l5_matches"].fillna(0) == 0).astype(int)
    out[VOLUME] = out[VOLUME].fillna(0)
    out["x_was_home"] = out["x_was_home"].astype(float)
    return out


def _classifier(kind: str) -> Pipeline:
    """One pipeline for one yes/no question, of the given kind."""
    if kind == "logreg":
        numeric = Pipeline(
            [("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
        )
        model = LogisticRegression(max_iter=2000)
    elif kind == "hgb":
        # Trees need no scaling and handle empty values themselves.
        numeric = "passthrough"
        model = HistGradientBoostingClassifier(random_state=SEED)
    else:
        raise ValueError(f"unknown model kind: {kind}")
    columns = ColumnTransformer(
        [
            ("num", numeric, NUMERIC),
            ("pos", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return Pipeline([("columns", columns), ("model", model)])


class MinutesModel:
    """P(plays) and P(60+ | plays), combined into P(60+) and appearance points."""

    def __init__(self, kind: str = "logreg") -> None:
        self.kind = kind
        self.plays = _classifier(kind)
        self.full_game = _classifier(kind)

    def fit(self, train: pd.DataFrame) -> MinutesModel:
        """Fit both questions on the training rows (already `prepare`d)."""
        self.plays.fit(train[NUMERIC + CATEGORICAL], train["y_played"])
        played = train[train["y_played"] == 1]
        self.full_game.fit(played[NUMERIC + CATEGORICAL], played["y_played_60"])
        return self

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Return p_play, p_60 and expected appearance points, one row per input row."""
        x = rows[NUMERIC + CATEGORICAL]
        p_play = self.plays.predict_proba(x)[:, 1]
        p_60 = p_play * self.full_game.predict_proba(x)[:, 1]
        return _result(rows, p_play, p_60)


def baseline_predict(train: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """The last-5 shares as probabilities; new players get the training rate."""
    new = rows["x_new_player"] == 1
    new_train = train[train["x_new_player"] == 1]
    p_play = np.where(new, new_train["y_played"].mean(), rows["x_l5_played"])
    p_60 = np.where(new, new_train["y_played_60"].mean(), rows["x_l5_played_60"])
    return _result(rows, p_play, p_60)


def _result(rows: pd.DataFrame, p_play: np.ndarray, p_60: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {"p_play": p_play, "p_60": p_60, "x_appearance": p_play + p_60}, index=rows.index
    )


def score(rows: pd.DataFrame, pred: pd.DataFrame) -> dict[str, float]:
    """How good the probabilities are.

    - Brier score: the average squared gap between the probability and what
      happened (0 or 1). Lower is better; it rewards honest probabilities.
    - AUC: how well the model ranks players who played above those who
      didn't (0.5 is a coin toss, 1 is perfect). It ignores calibration.
    - Appearance RMSE: error in appearance points (0, 1 or 2), squared before
      averaging. This is the one to judge expected points by: the average
      outcome is exactly what minimises it.
    - Appearance MAE, shown for reference only. MAE is minimised by the
      *median* outcome, not the average, so it rewards confident 0-or-2
      guesses (like the baseline's "played 5 of 5") over honest
      probabilities, which expected points need.
    """
    actual_app = rows["y_played"] + rows["y_played_60"]
    gap = actual_app - pred["x_appearance"]
    return {
        "brier_play": brier_score_loss(rows["y_played"], pred["p_play"]),
        "auc_play": roc_auc_score(rows["y_played"], pred["p_play"]),
        "brier_60": brier_score_loss(rows["y_played_60"], pred["p_60"]),
        "auc_60": roc_auc_score(rows["y_played_60"], pred["p_60"]),
        "rmse_appearance": float(np.sqrt((gap**2).mean())),
        "mae_appearance": float(gap.abs().mean()),
    }


def calibration_table(rows: pd.DataFrame, pred: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Predicted vs actual P(plays) in bands of predicted probability."""
    band = pd.cut(pred["p_play"], np.linspace(0, 1, bins + 1), include_lowest=True)
    t = pd.DataFrame({"band": band, "pred": pred["p_play"], "actual": rows["y_played"]})
    return t.groupby("band", observed=True).agg(
        rows=("actual", "size"), predicted=("pred", "mean"), actual=("actual", "mean")
    )


def validate(df: pd.DataFrame, rounds: tuple[Round, ...] = VALIDATION_ROUNDS) -> pd.DataFrame:
    """Score the baseline and both models on each round; one row per (round, model)."""
    results = []
    for rnd in rounds:
        train, check = split(df, rnd)
        candidates = {"baseline": baseline_predict(train, check)}
        for kind in ("logreg", "hgb"):
            candidates[kind] = MinutesModel(kind).fit(train).predict(check)
        for name, pred in candidates.items():
            results.append({"check": rnd.check, "model": name, **score(check, pred)})
    return pd.DataFrame(results)


def main() -> None:
    """Print the validation report and a calibration table for round 2."""
    df = prepare(load_features(COLUMNS))
    report = validate(df)
    pd.set_option("display.width", 120)
    print(report.round(4).to_string(index=False))

    train, check = split(df, VALIDATION_ROUNDS[-1])
    for kind in ("logreg", "hgb"):
        pred = MinutesModel(kind).fit(train).predict(check)
        print(f"\nCalibration, P(plays), {kind}, {VALIDATION_ROUNDS[-1].check}:")
        print(calibration_table(check, pred).round(3).to_string())


if __name__ == "__main__":
    main()
