"""The DefCon model: how likely an outfield player is to earn defensive-contribution points.

From 2025-26, FPL gives 2 points for 10+ clearances, blocks, interceptions
and tackles (CBIT) by a defender, or 12+ CBIT plus recoveries (CBIRT) by a
midfielder or forward. Goalkeepers can't earn them, so they are left out.

One yes/no question per match, split the same way as minutes:

    P(DefCon) = P(plays) x P(hits the threshold | plays)

P(plays) comes from the minutes model. The second part is learned here,
only from matches the player played.

Data: DefCon exists only from 2025-26, so this model has its own split
(evaluation.defcon_split): train on 2025-26 GW1-25, check on GW26-38. That
is ~13,000 played rows, far fewer than the other components have, which
favours a simple model. 2026-27 is the test, at the end of Phase 2.
In the first gameweeks of 2025-26 the DefCon features are empty (the
window reaches back into 2024-25, which has no DefCon data).

Features: the player's own recent DefCon actions per 90 and hit rate, how
much he plays, and the match: a team that has the ball a lot defends less,
and a strong attacking opponent makes it defend more.

Candidates:
- baseline: the player's DefCon hit rate in his recent 60-minute matches,
  times his share of 60-minute matches (0 with no history);
- logistic regression;
- gradient boosting (HistGradientBoosting).

Result (2026-12-25, check 2025-26 GW26-38): both models beat the baseline
on Brier (0.039 vs 0.044) and AUC (0.90 vs 0.79), and edge it on rank
(DEF + MID 0.31 vs 0.30). Logistic regression and boosting tie on all
three. Chosen: logistic regression (simpler, little data). Both
predict too many hits: 16% (logreg) and 10% (boosting) above the actual
count. Minutes are right (0.98 of matches played); the excess is in
P(hit | plays), more than the small late-season drop in hit rates
explains. Watch it on 2026-27 before tuning it on 13 gameweeks.

Run `uv run python -m fpl_copilot.defcon_model` for the validation report.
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

from fpl_copilot import minutes_model
from fpl_copilot.evaluation import defcon_split, load_features, rank_score

SEED = 42
KINDS = ("logreg", "hgb")
POSITIONS = ("DEF", "MID", "FWD")

DEFCON = [f"x_l{n}_{stat}" for n in (5, 10) for stat in ("defcon_actions_p90", "defcon_hit_rate")]
TEAM = [
    "x_team_gf", "x_team_xg_for", "x_team_ga",
    "x_opp_gf", "x_opp_xg_for", "x_opp_ga",
]  # fmt: skip
NUMERIC = [*minutes_model.VOLUME, "x_new_player", "x_was_home", *DEFCON, *TEAM]
CATEGORICAL = ["position"]

TARGET = "y_defcon_hit"
COLUMNS = sorted(set(minutes_model.COLUMNS) | {*DEFCON, *TEAM, TARGET})


def _classifier(kind: str) -> Pipeline:
    """One pipeline for P(hits the threshold | plays), of the given kind."""
    if kind == "logreg":
        numeric = Pipeline(
            [
                ("fill", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]
        )
        model = LogisticRegression(max_iter=2000)
    elif kind == "hgb":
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


def outfield(df: pd.DataFrame) -> pd.DataFrame:
    """Only the positions that can earn DefCon points."""
    return df[df["position"].isin(POSITIONS)]


class DefconModel:
    """P(hits the DefCon threshold | plays), learned from matches the player played."""

    def __init__(self, kind: str = "logreg") -> None:
        self.kind = kind
        self.pipeline = _classifier(kind)

    def fit(self, train: pd.DataFrame) -> DefconModel:
        """Fit on outfield training rows (already `minutes_model.prepare`d)."""
        played = train[train["y_played"] == 1]
        self.pipeline.fit(played[NUMERIC + CATEGORICAL], played[TARGET])
        return self

    def predict_if_plays(self, rows: pd.DataFrame) -> np.ndarray:
        """P(hits the threshold | plays), one value per row."""
        return self.pipeline.predict_proba(rows[NUMERIC + CATEGORICAL])[:, 1]


def baseline_predict(rows: pd.DataFrame) -> np.ndarray:
    """Recent hit rate in 60-minute matches x share of 60-minute matches."""
    return (rows["x_l5_defcon_hit_rate"] * rows["x_l5_played_60"]).fillna(0).to_numpy()


def score(rows: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    """Brier, AUC, predicted / actual hits, and the rank score for DEF + MID, DEF, MID.

    Forwards almost never hit the threshold (under 1% of matches; in
    GW26-38 of 2025-26 only 5 gameweeks had any forward hit), so a rank
    score for them mostly measures noise: they count in Brier, AUC and the
    ratio, but not in the rank scores.
    """
    y = rows[TARGET].to_numpy()
    s = pd.Series(pred, index=rows.index)
    return {
        "brier": brier_score_loss(y, pred),
        "auc": roc_auc_score(y, pred),
        "ratio": float(pred.sum() / y.sum()),
        "rank": rank_score(rows[rows["position"].isin(["DEF", "MID"])], s, TARGET),
        **{
            f"rank_{pos}": rank_score(rows[rows["position"] == pos], s, TARGET)
            for pos in ("DEF", "MID")
        },
    }


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Score the baseline and both model kinds on 2025-26 GW26-38."""
    train, check = defcon_split(outfield(df))
    # P(plays) from the minutes model trained on everything before the check
    # rows, so it knows this season's first 25 gameweeks too.
    before = df[(df["season"] < train["season"].min()) | df.index.isin(train.index)]
    p_play = minutes_model.MinutesModel("hgb").fit(before).predict(check)["p_play"]
    preds = {"baseline": baseline_predict(check)}
    for kind in KINDS:
        preds[kind] = np.asarray(p_play) * DefconModel(kind).fit(train).predict_if_plays(check)
    return pd.DataFrame([{"model": name, **score(check, p)} for name, p in preds.items()])


def main() -> None:
    """Print the validation report."""
    df = minutes_model.prepare(load_features(COLUMNS))
    pd.set_option("display.width", 160)
    print(validate(df).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
