"""Shared machinery for the "how many?" components: goals, assists, and later saves.

Each such component is a small count per match (0, 1, sometimes 2 or 3),
split into two questions, the same way the minutes model is:

    expected count = P(plays) x E[count | plays]

- P(plays) comes from the minutes model.
- E[count | plays] is learned here, only from rows where the player played.

Why split it? A player who is dropped records 0 for a reason that has
nothing to do with his finishing or passing. Kept apart, the two parts can
be read and checked on their own, and in Phase 3 team news ("doubtful",
"injured") can change P(plays) without retraining the count part.

Both model kinds use a Poisson loss: it predicts an average rate, never a
negative one, and it is the textbook choice for counts.
- "poisson": Poisson regression, one weight per feature, simple and readable;
- "hgb": gradient boosting (HistGradientBoosting) with a Poisson loss.

The baseline for each component is its per-match average over the last 5
gameweeks (all matches, played or not), so it already includes how often
the player plays.

Some features are empty in some rows: per-90 rates under 90 minutes, and
xG/xA before 2022-23. Boosting handles empty values itself; the regression
fills them with the training median and gets a "was empty" flag column, so
it can tell the difference.

A component module (goals_model.py, assists_model.py) supplies a `Spec`:
its target, its features and its baseline column.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fpl_copilot import minutes_model
from fpl_copilot.evaluation import VALIDATION_ROUNDS, Round, rank_score, split

SEED = 42
CATEGORICAL = ["position"]
KINDS = ("poisson", "hgb")


@dataclass(frozen=True)
class Spec:
    """What one count component predicts and from which features."""

    target: str  # e.g. "y_goals"
    numeric: tuple[str, ...]  # feature columns (after minutes_model.prepare)
    baseline_p90: str  # last-5 per-90 rate the baseline uses, e.g. "x_l5_goals_p90"
    # Which players the component is for (saves: goalkeepers only), and the
    # positions to report a separate rank score for.
    positions: tuple[str, ...] = ("GK", "DEF", "MID", "FWD")
    rank_positions: tuple[str, ...] = ("DEF", "MID", "FWD")

    @property
    def columns(self) -> list[str]:
        """Every column to read from `features` for this component."""
        wanted = set(minutes_model.COLUMNS) | set(self.numeric) | {self.target, self.baseline_p90}
        wanted.discard("x_new_player")  # made by minutes_model.prepare, not stored
        return sorted(wanted)


def _regressor(spec: Spec, kind: str) -> Pipeline:
    """One pipeline predicting E[count | plays], of the given kind."""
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
        numeric = "passthrough"  # trees need no scaling and handle empty values
        model = HistGradientBoostingRegressor(loss="poisson", random_state=SEED)
    else:
        raise ValueError(f"unknown model kind: {kind}")
    columns = ColumnTransformer(
        [
            ("num", numeric, list(spec.numeric)),
            ("pos", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return Pipeline([("columns", columns), ("model", model)])


class CountModel:
    """E[count | plays] for one component, learned from rows where the player played."""

    def __init__(self, spec: Spec, kind: str = "poisson") -> None:
        self.spec = spec
        self.kind = kind
        self.pipeline = _regressor(spec, kind)

    def _x(self, rows: pd.DataFrame) -> pd.DataFrame:
        return rows[[*self.spec.numeric, *CATEGORICAL]]

    def fit(self, train: pd.DataFrame) -> CountModel:
        """Fit on the training rows (already `minutes_model.prepare`d)."""
        played = train[train["y_played"] == 1]
        self.pipeline.fit(self._x(played), played[self.spec.target])
        return self

    def predict_if_plays(self, rows: pd.DataFrame) -> np.ndarray:
        """E[count | plays], one value per row."""
        return self.pipeline.predict(self._x(rows))


def expected_count(p_play: pd.Series | np.ndarray, if_plays: np.ndarray) -> np.ndarray:
    """Combine the two parts: P(plays) x E[count | plays]."""
    return np.asarray(p_play) * np.asarray(if_plays)


def expected_floor_div(lam: np.ndarray, n: int, max_count: int = 40) -> np.ndarray:
    """E[floor(count / n)] when the count is Poisson with mean `lam`.

    FPL scores some counts in steps: 1 point per 3 saves, -1 per 2 goals
    conceded. The expected number of steps is not lam / n (that would give
    a third of a point for a single save), so it is summed over the Poisson
    probabilities of 0..max_count; beyond 40 they are negligible here.
    """
    lam = np.asarray(lam, dtype=float)
    k = np.arange(max_count + 1)
    return poisson.pmf(k[None, :], lam[:, None]) @ (k // n)


def baseline_predict(spec: Spec, rows: pd.DataFrame) -> np.ndarray:
    """Per-match count over the last 5 gameweeks; 0 when there is no history.

    rate per 90 x average minutes per match / 90 = count per match. Under
    90 minutes the rate is empty, and so few minutes mean ~0 anyway.
    """
    per_match = rows[spec.baseline_p90] * rows["x_l5_minutes"] / 90
    return per_match.fillna(0).to_numpy()


def score(spec: Spec, rows: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    """How good the expected counts are, over every check row.

    - Poisson deviance: the natural error for counts; lower is better.
      Predictions are floored at 0.001 for it, because a forecast of exactly
      0 for a player who then scores counts as infinitely wrong.
    - RMSE: squared error; the average outcome minimises it, so it rewards
      honest expectations, which is what expected points need.
    - MAE, for reference only: the median (0 for nearly everyone) minimises
      it, so it flatters forecasts that are too low.
    - Ratio: total predicted / total actual. 1.0 means the model expects as
      many as there were.
    - Rank: the plan's Spearman score within (gameweek, position), overall
      and for each of `spec.rank_positions` separately.
    """
    y = rows[spec.target].to_numpy()
    gap = y - pred
    s = pd.Series(pred, index=rows.index)
    return {
        "deviance": mean_poisson_deviance(y, np.maximum(pred, 1e-3)),
        "rmse": float(np.sqrt((gap**2).mean())),
        "mae": float(np.abs(gap).mean()),
        "ratio": float(pred.sum() / y.sum()),
        "rank": rank_score(rows, s, spec.target),
        **{
            f"rank_{pos}": rank_score(rows[rows["position"] == pos], s, spec.target)
            for pos in spec.rank_positions
        },
    }


def candidates(spec: Spec, train: pd.DataFrame, check: pd.DataFrame) -> dict[str, np.ndarray]:
    """Expected counts on the check rows from the baseline and both model kinds.

    The models use P(plays) from the gradient-boosting minutes model, the
    one chosen there, fitted on the same training seasons.
    """
    p_play = minutes_model.MinutesModel("hgb").fit(train).predict(check)["p_play"]
    out = {"baseline": baseline_predict(spec, check)}
    for kind in KINDS:
        if_plays = CountModel(spec, kind).fit(train).predict_if_plays(check)
        out[kind] = expected_count(p_play, if_plays)
    return out


def validate(
    spec: Spec, df: pd.DataFrame, rounds: tuple[Round, ...] = VALIDATION_ROUNDS
) -> pd.DataFrame:
    """Score every candidate on each round; one row per (round, model)."""
    results = []
    for rnd in rounds:
        train, check = split(df[df["position"].isin(spec.positions)], rnd)
        for name, pred in candidates(spec, train, check).items():
            results.append({"check": rnd.check, "model": name, **score(spec, check, pred)})
    return pd.DataFrame(results)
