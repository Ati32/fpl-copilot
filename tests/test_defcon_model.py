"""Tests for the DefCon model and its own split (evaluation.defcon_split).

Small made-up tables only: no database, no internet.
"""

import numpy as np
import pandas as pd
import pytest

from fpl_copilot import defcon_model as dm
from fpl_copilot.evaluation import DEFCON_TRAIN_UNTIL_GW, defcon_split
from fpl_copilot.minutes_model import prepare


def fake_features(seed: int = 0) -> pd.DataFrame:
    """2024-25 and 2025-26 rows; players with more DefCon actions hit more often."""
    rng = np.random.default_rng(seed)
    n = 3000
    df = pd.DataFrame(
        {
            "season": rng.choice(["2024-25", "2025-26"], n),
            "code": np.arange(n),
            "fixture": 1,
            "gw": rng.integers(1, 39, n),
            "web_name": "p",
            "position": rng.choice(["GK", "DEF", "MID", "FWD"], n),
        }
    )
    share = rng.uniform(0, 1, n)
    actions = rng.uniform(0, 14, n)  # CBIT(R) per 90 lately
    for col in dm.minutes_model.VOLUME:
        df[col] = share * (5 if "matches" in col else 90 if "minutes" in col else 1)
    for col in dm.minutes_model.CONTEXT + dm.TEAM:
        df[col] = rng.uniform(0, 2, n)
    for col in dm.DEFCON:
        df[col] = actions if "actions" in col else actions / 14
    df["y_played"] = (rng.uniform(0, 1, n) < share).astype(int)
    df["y_played_60"] = df["y_played"]
    df[dm.TARGET] = df["y_played"] * (rng.uniform(0, 14, n) < actions - 4).astype(int)
    return df


def test_defcon_split_uses_2025_26_only_and_splits_at_gameweek_25():
    train, check = defcon_split(fake_features())
    assert set(train["season"]) == set(check["season"]) == {"2025-26"}
    assert train["gw"].max() == DEFCON_TRAIN_UNTIL_GW
    assert check["gw"].min() == DEFCON_TRAIN_UNTIL_GW + 1


def test_outfield_drops_goalkeepers():
    assert "GK" not in set(dm.outfield(fake_features())["position"])


@pytest.mark.parametrize("kind", ["logreg", "hgb"])
def test_more_defensive_actions_mean_a_higher_chance(kind):
    train, check = defcon_split(dm.outfield(prepare(fake_features())))
    p = dm.DefconModel(kind).fit(train).predict_if_plays(check)
    assert ((p >= 0) & (p <= 1)).all()
    assert np.corrcoef(p, check["x_l5_defcon_actions_p90"])[0, 1] > 0.5


def test_baseline_is_zero_without_history():
    rows = pd.DataFrame({"x_l5_defcon_hit_rate": [0.5, np.nan], "x_l5_played_60": [0.8, 0.0]})
    assert dm.baseline_predict(rows).tolist() == pytest.approx([0.4, 0.0])


def test_validate_reports_all_candidates():
    report = dm.validate(prepare(fake_features()))
    assert report["model"].tolist() == ["baseline", "logreg", "hgb"]
