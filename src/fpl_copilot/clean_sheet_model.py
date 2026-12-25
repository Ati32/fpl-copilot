"""The clean-sheet / goals-conceded model: one per team, per fixture.

A clean sheet is not something a defender does alone: the whole team
keeps it. So this model works on team-match rows (one per team per
fixture), not player rows, and predicts one number:

    lambda = expected goals the team concedes in this fixture

Goals conceded are counted with a Poisson loss, as goals are. If the goals
conceded follow a Poisson distribution with mean lambda, then

    P(team keeps a clean sheet) = P(0 goals) = exp(-lambda)

and the same lambda also gives the expected "-1 per 2 goals conceded"
penalty for goalkeepers and defenders (`expected_conceded_penalty`). One
number feeds both scoring rules, so they can never contradict each other.

Per player, FPL only awards a clean sheet after 60+ minutes, so

    P(clean-sheet points) ~ P(60+) x P(team clean sheet)

with P(60+) from the minutes model. (Strictly, a player subbed off at 70
keeps his clean sheet even if a goal comes at 80, so this slightly
understates it.)

Candidates, compared on the validation rounds (see evaluation.py):
- baseline: lambda = the team's goals conceded per match over the last 10
  gameweeks, and P(CS) = its clean-sheet rate over the same window;
- Poisson regression on team and opponent form;
- gradient boosting (HistGradientBoosting, Poisson loss).

Chosen (2026-12-25): Poisson regression, a clear win this time, not a
tie. Best on both rounds in deviance (1.12 vs 1.20-1.27), clean-sheet Brier
and AUC (0.63-0.66 vs 0.56-0.57 baseline), and player rank (0.24-0.28 vs
0.13-0.17). Boosting is worse than the regression here: one row per team-match
(760 a season) is a small, noisy table for trees. exp(-lambda) is honest
in 2024-25 (predicted / actual clean sheets 1.00); in 2023-24 it is 1.15
because that season had unusually many goals (1.64 per team-match against
~1.4), which no model trained on earlier seasons could know.

Run `uv run python -m fpl_copilot.clean_sheet_model` for the validation report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import brier_score_loss, mean_poisson_deviance, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fpl_copilot import minutes_model
from fpl_copilot.evaluation import VALIDATION_ROUNDS, Round, load_features, rank_score, split

SEED = 42
KINDS = ("poisson", "hgb")

# Our defence and their attack, as averages per match over the last 10
# gameweeks (features.py). Our attack and their defence stay in too: a team
# that dominates the ball concedes less, and a weak opponent sits deeper.
TEAM_FEATURES = [
    f"x_{side}_{stat}"
    for side in ("team", "opp")
    for stat in ("gf", "ga", "xg_for", "xg_against", "clean_sheet")
]
NUMERIC = [*TEAM_FEATURES, "x_was_home"]
TARGET = "y_team_conceded"

TEAM_KEY = ["season", "fixture", "team"]
# The per-player check needs these as well.
PLAYER_COLUMNS = ["y_clean_sheet", "x_l5_clean_sheet_rate"]
COLUMNS = sorted(set(minutes_model.COLUMNS) | {*TEAM_FEATURES, TARGET, "team", *PLAYER_COLUMNS})


def team_rows(df: pd.DataFrame) -> pd.DataFrame:
    """One row per team per fixture, from the player rows.

    Every player of a team in a fixture has the same team features and the
    same goals conceded, so the first row of each group is the team's row.
    """
    cols = [*TEAM_KEY, "gw", *NUMERIC, TARGET]
    out = df[cols].drop_duplicates(TEAM_KEY).reset_index(drop=True)
    out["x_was_home"] = out["x_was_home"].astype(float)
    return out


def _regressor(kind: str) -> Pipeline:
    """One pipeline predicting lambda, of the given kind."""
    if kind == "poisson":
        # Promoted teams have no form in the window: fill with the median
        # and flag it, so the model can learn "promoted" means "concedes more".
        numeric = Pipeline(
            [
                ("fill", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]
        )
        model = PoissonRegressor(alpha=1e-4, max_iter=1000)
    elif kind == "hgb":
        numeric = "passthrough"
        model = HistGradientBoostingRegressor(loss="poisson", random_state=SEED)
    else:
        raise ValueError(f"unknown model kind: {kind}")
    return Pipeline([("columns", ColumnTransformer([("num", numeric, NUMERIC)])), ("model", model)])


class CleanSheetModel:
    """lambda (expected goals conceded) per team per fixture, and what follows from it."""

    def __init__(self, kind: str = "poisson") -> None:
        self.kind = kind
        self.pipeline = _regressor(kind)

    def fit(self, teams: pd.DataFrame) -> CleanSheetModel:
        """Fit on team rows (`team_rows`)."""
        self.pipeline.fit(teams[NUMERIC], teams[TARGET])
        return self

    def predict_lambda(self, teams: pd.DataFrame) -> np.ndarray:
        """Expected goals conceded, one value per team row."""
        return self.pipeline.predict(teams[NUMERIC])


def p_clean_sheet(lam: np.ndarray) -> np.ndarray:
    """P(0 goals) under a Poisson distribution with mean lambda."""
    return np.exp(-np.asarray(lam))


def expected_conceded_penalty(lam: np.ndarray, max_goals: int = 15) -> np.ndarray:
    """E[floor(goals / 2)]: the expected number of "-1 per 2 conceded" deductions.

    Summed over the Poisson probabilities of 0..max_goals goals; beyond 15
    the probability is negligible for any real lambda.
    """
    lam = np.asarray(lam, dtype=float)
    k = np.arange(max_goals + 1)
    probs = poisson.pmf(k[None, :], lam[:, None])
    return probs @ (k // 2)


def baseline_lambda(teams: pd.DataFrame, train_teams: pd.DataFrame) -> np.ndarray:
    """The team's recent goals conceded per match; the training average if none."""
    return teams["x_team_ga"].fillna(train_teams[TARGET].mean()).to_numpy()


def baseline_p_clean_sheet(teams: pd.DataFrame, train_teams: pd.DataFrame) -> np.ndarray:
    """The team's recent clean-sheet rate; the training rate if none."""
    rate = (train_teams[TARGET] == 0).mean()
    return teams["x_team_clean_sheet"].fillna(rate).to_numpy()


def score_teams(teams: pd.DataFrame, lam: np.ndarray, p_cs: np.ndarray) -> dict[str, float]:
    """Team-level scores.

    - deviance and RMSE of goals conceded (lower is better);
    - Brier score and AUC of P(clean sheet) (see minutes_model.score);
    - cs_ratio: predicted / actual number of clean sheets (1.0 = right
      on average). This is the check that exp(-lambda) is honest: if goals
      were more spread out than Poisson allows, clean sheets would come out
      too few.
    """
    y = teams[TARGET].to_numpy()
    cs = (y == 0).astype(int)
    return {
        "deviance": mean_poisson_deviance(y, np.maximum(lam, 1e-3)),
        "rmse": float(np.sqrt(((y - lam) ** 2).mean())),
        "brier_cs": brier_score_loss(cs, p_cs),
        "auc_cs": roc_auc_score(cs, p_cs),
        "cs_ratio": float(p_cs.sum() / cs.sum()),
    }


def score_players(players: pd.DataFrame, p_cs_points: np.ndarray) -> dict[str, float]:
    """Player-level: Brier of P(clean-sheet points) and the rank score for GK, DEF, MID."""
    s = pd.Series(p_cs_points, index=players.index)
    return {
        "brier_player": brier_score_loss(players["y_clean_sheet"], p_cs_points),
        **{
            f"rank_{pos}": rank_score(players[players["position"] == pos], s, "y_clean_sheet")
            for pos in ("GK", "DEF", "MID")
        },
    }


def validate(df: pd.DataFrame, rounds: tuple[Round, ...] = VALIDATION_ROUNDS) -> pd.DataFrame:
    """Score the baseline and both model kinds on each round; one row per (round, model)."""
    results = []
    for rnd in rounds:
        train, check = split(df, rnd)
        train_t, check_t = team_rows(train), team_rows(check)
        p_60 = minutes_model.MinutesModel("hgb").fit(train).predict(check)["p_60"].to_numpy()

        lams = {"baseline": baseline_lambda(check_t, train_t)}
        p_cs = {"baseline": baseline_p_clean_sheet(check_t, train_t)}
        for kind in KINDS:
            lams[kind] = CleanSheetModel(kind).fit(train_t).predict_lambda(check_t)
            p_cs[kind] = p_clean_sheet(lams[kind])

        for name in lams:
            # Hand each player his team's P(clean sheet) for that fixture.
            team_p = check_t[TEAM_KEY].assign(p_cs=p_cs[name])
            per_player = check[TEAM_KEY].merge(team_p, on=TEAM_KEY, how="left")["p_cs"]
            if name == "baseline":  # the player's own recent record
                p_points = (check["x_l5_played_60"] * check["x_l5_clean_sheet_rate"]).fillna(0)
            else:
                p_points = p_60 * per_player.to_numpy()
            results.append(
                {
                    "check": rnd.check,
                    "model": name,
                    **score_teams(check_t, lams[name], p_cs[name]),
                    **score_players(check, np.asarray(p_points)),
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
