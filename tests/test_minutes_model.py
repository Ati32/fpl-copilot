"""Tests for the season split (evaluation.py) and the minutes model.

They use a small made-up table, so they run in about a second and need
neither the real database nor the internet.
"""

import numpy as np
import pandas as pd
import pytest

from fpl_copilot.evaluation import TEST_ROUND, VALIDATION_ROUNDS, split
from fpl_copilot.minutes_model import (
    CONTEXT,
    VOLUME,
    MinutesModel,
    baseline_predict,
    prepare,
    score,
)

SEASONS = ["2016-17", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]


def fake_features(rows_per_season: int = 200, seed: int = 0) -> pd.DataFrame:
    """Rows shaped like the `features` table: regulars play, fringe players don't."""
    rng = np.random.default_rng(seed)
    frames = []
    for season in SEASONS:
        n = rows_per_season
        share = rng.uniform(0, 1, n)  # share of the last 5 matches played
        df = pd.DataFrame(
            {
                "season": season,
                "code": np.arange(n),
                "fixture": 1,
                "gw": 1,
                "web_name": "p",
                "position": rng.choice(["GK", "DEF", "MID", "FWD"], n),
            }
        )
        for col in VOLUME:
            df[col] = share * (5 if "matches" in col else 1)
        for col in CONTEXT:
            df[col] = rng.uniform(0, 2, n)
        df["y_played"] = (rng.uniform(0, 1, n) < share).astype(int)
        df["y_played_60"] = df["y_played"] * (rng.uniform(0, 1, n) < share).astype(int)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def test_split_trains_on_earlier_seasons_only():
    df = fake_features()
    train, check = split(df, VALIDATION_ROUNDS[0])
    assert train["season"].max() == "2022-23"
    assert set(check["season"]) == {"2023-24"}
    assert "2026-27" not in set(train["season"])


def test_split_refuses_test_season_unless_asked():
    df = fake_features()
    with pytest.raises(ValueError, match="test season"):
        split(df, TEST_ROUND)
    train, check = split(df, TEST_ROUND, allow_test=True)
    assert set(check["season"]) == {"2025-26"}


def test_prepare_flags_players_without_history():
    df = fake_features().head(3).copy()
    df.loc[0, VOLUME] = np.nan  # a new signing: no matches in the window
    out = prepare(df)
    assert out["x_new_player"].tolist()[0] == 1
    assert out.loc[0, VOLUME].eq(0).all()


@pytest.mark.parametrize("kind", ["logreg", "hgb"])
def test_full_game_probability_never_exceeds_playing(kind):
    df = prepare(fake_features())
    train, check = split(df, VALIDATION_ROUNDS[0])
    pred = MinutesModel(kind).fit(train).predict(check)
    assert (pred["p_60"] <= pred["p_play"] + 1e-12).all()
    assert pred["p_play"].between(0, 1).all()
    assert np.allclose(pred["x_appearance"], pred["p_play"] + pred["p_60"])


def test_model_learns_that_regulars_play_more():
    df = prepare(fake_features(rows_per_season=400))
    train, check = split(df, VALIDATION_ROUNDS[0])
    pred = MinutesModel("logreg").fit(train).predict(check)
    regular = check["x_l5_played"] > 0.8
    fringe = check["x_l5_played"] < 0.2
    assert pred.loc[regular, "p_play"].mean() > pred.loc[fringe, "p_play"].mean() + 0.4
    assert score(check, pred)["auc_play"] > 0.7


def test_baseline_gives_new_players_the_training_rate():
    df = prepare(fake_features())
    df.loc[df.index[:20], "x_new_player"] = 1
    train, check = split(df, VALIDATION_ROUNDS[0])
    pred = baseline_predict(train, check)
    new_rate = train.loc[train["x_new_player"] == 1, "y_played"].mean()
    new_in_check = check["x_new_player"] == 1
    assert np.allclose(pred.loc[new_in_check, "p_play"], new_rate)
    assert np.allclose(pred.loc[~new_in_check, "p_play"], check.loc[~new_in_check, "x_l5_played"])
