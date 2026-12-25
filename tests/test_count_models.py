"""Tests for the count models (goals, assists, saves, bonus; count_model.py) and the rank score.

Small made-up tables only: no database, no internet, about a second.
"""

import numpy as np
import pandas as pd
import pytest

from fpl_copilot import assists_model as am
from fpl_copilot import bonus_model as bm
from fpl_copilot import count_model as cm
from fpl_copilot import goals_model as gm
from fpl_copilot import saves_model as sm
from fpl_copilot.evaluation import VALIDATION_ROUNDS, rank_score, split
from fpl_copilot.minutes_model import prepare

SEASONS = ["2016-17", "2021-22", "2022-23", "2023-24", "2024-25"]


def fake_features(rows_per_season: int = 400, seed: int = 0) -> pd.DataFrame:
    """Rows shaped like `features`: some players are better finishers than others."""
    rng = np.random.default_rng(seed)
    frames = []
    for season in SEASONS:
        n = rows_per_season
        share = rng.uniform(0, 1, n)
        talent = rng.uniform(0, 0.8, n)  # true goals per match when playing
        df = pd.DataFrame(
            {
                "season": season,
                "code": np.arange(n),
                "fixture": 1,
                "gw": rng.integers(1, 4, n),
                "web_name": "p",
                "position": rng.choice(["DEF", "MID", "FWD"], n),
            }
        )
        for col in gm.minutes_model.VOLUME:
            df[col] = share * (5 if "matches" in col else 90 if "minutes" in col else 1)
        for col in gm.minutes_model.CONTEXT + gm.TEAM:
            df[col] = rng.uniform(0, 2, n)
        for col in gm.ATTACK:
            df[col] = talent + rng.normal(0, 0.05, n)
        if season < "2022-23":  # no xG/xA in older seasons
            df[[c for c in gm.ATTACK if "_xg_" in c or "_xa_" in c]] = np.nan
        df["y_played"] = (rng.uniform(0, 1, n) < share).astype(int)
        df["y_played_60"] = df["y_played"]
        df["y_goals"] = df["y_played"] * rng.poisson(talent)
        df["y_assists"] = df["y_played"] * rng.poisson(talent / 2)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("kind", ["poisson", "hgb"])
def test_model_predicts_more_goals_for_better_finishers(kind):
    df = prepare(fake_features())
    train, check = split(df, VALIDATION_ROUNDS[1])
    pred = gm.GoalsModel(kind).fit(train).predict_if_plays(check)
    assert (pred >= 0).all()
    talent = check["x_l5_goals_p90"]
    assert np.corrcoef(pred, talent)[0, 1] > 0.5  # noise alone gives ~0


def test_model_copes_with_missing_xg_in_old_seasons():
    df = prepare(fake_features())
    train, check = split(df, VALIDATION_ROUNDS[0])
    assert train["x_l5_xg_p90"].isna().any()
    pred = gm.GoalsModel("poisson").fit(train).predict_if_plays(check)
    assert np.isfinite(pred).all()


def test_expected_goals_is_zero_when_player_will_not_play():
    out = gm.expected_goals(np.array([0.0, 0.5, 1.0]), np.array([0.4, 0.4, 0.4]))
    assert out.tolist() == pytest.approx([0.0, 0.2, 0.4])


def test_baseline_is_goals_per_match_and_zero_without_history():
    rows = pd.DataFrame({"x_l5_goals_p90": [0.9, np.nan], "x_l5_minutes": [45.0, 0.0]})
    assert gm.baseline_predict(rows).tolist() == pytest.approx([0.45, 0.0])


def test_assists_model_learns_from_its_own_target():
    df = prepare(fake_features())
    train, check = split(df, VALIDATION_ROUNDS[1])
    goals = gm.GoalsModel().fit(train).predict_if_plays(check)
    assists = am.AssistsModel().fit(train).predict_if_plays(check)
    # Fake assists are half of fake goals, so the assists model must predict less.
    assert assists.mean() == pytest.approx(goals.mean() / 2, rel=0.25)


def test_spec_reads_target_baseline_and_minutes_columns_but_not_derived_ones():
    cols = am.SPEC.columns
    assert {"y_assists", "x_l5_assists_p90", "y_played", "x_l5_minutes"} <= set(cols)
    assert "x_new_player" not in cols  # made by prepare(), not in the table


def test_unknown_model_kind_is_refused():
    with pytest.raises(ValueError, match="unknown model kind"):
        cm.CountModel(gm.SPEC, "forest")


# --- rank_score ------------------------------------------------------------------


def rank_rows(pred, actual, played=None, position="MID", gw=1):
    n = len(pred)
    return pd.DataFrame(
        {
            "season": "2023-24",
            "gw": gw,
            "code": np.arange(n),
            "position": position,
            "x_l5_played": played if played is not None else [1.0] * n,
            "y_goals": actual,
            "pred": pred,
        }
    )


def test_rank_score_is_one_for_a_perfect_order_and_minus_one_reversed():
    t = rank_rows([0.1, 0.2, 0.3], [0, 1, 2])
    assert rank_score(t, t["pred"], "y_goals") == pytest.approx(1.0)
    assert rank_score(t, -t["pred"], "y_goals") == pytest.approx(-1.0)


def test_rank_score_ignores_players_who_have_not_played_lately():
    # The non-player (x_l5_played = 0) would break the perfect order.
    t = rank_rows([0.1, 0.2, 0.3, 0.9], [0, 1, 2, 0], played=[1, 1, 1, 0])
    assert rank_score(t, t["pred"], "y_goals") == pytest.approx(1.0)


def test_rank_score_sums_a_double_gameweek_and_skips_flat_groups():
    t = rank_rows([0.1, 0.2, 0.3], [0, 0, 1])
    t.loc[3] = ["2023-24", 1, 0, "MID", 1.0, 2, 0.1]  # player 0's second match
    flat = rank_rows([0.1, 0.2], [0, 0], position="DEF")  # nobody scored: skipped
    both = pd.concat([t, flat], ignore_index=True)
    # Player 0 now has 2 goals (top) but the lowest prediction (0.2 summed).
    expected = pd.Series([0.2, 0.2, 0.3]).rank().corr(pd.Series([2, 0, 1]).rank())
    assert rank_score(both, both["pred"], "y_goals") == pytest.approx(expected)


# --- saves (goalkeepers only, points in steps of 3) --------------------------------


@pytest.mark.parametrize("lam", [0.5, 3.0, 6.0])
def test_expected_floor_div_matches_the_definition(lam):
    from scipy.stats import poisson

    k = np.arange(100)
    expected = (poisson.pmf(k, lam) * (k // 3)).sum()
    assert cm.expected_floor_div(np.array([lam]), 3)[0] == pytest.approx(expected)


def test_one_expected_save_is_worth_far_less_than_a_third_of_a_point():
    # Most of the time 1 expected save means 0-2 saves, worth 0 points.
    assert sm.expected_save_points(np.array([1.0]), np.array([1.0]))[0] < 0.1


def test_saves_validation_uses_goalkeepers_only():
    df = fake_features()
    df["position"] = np.where(df["code"] % 2 == 0, "GK", "DEF")
    df["y_saves"] = np.where(df["position"] == "GK", df["y_played"] * 3, 0)
    for col in sm.NUMERIC:
        if col not in df:
            df[col] = 1.0
    report = sm.validate(prepare(df))
    assert set(report["model"]) == {"baseline", "poisson", "hgb"}
    assert "rank_GK" in report and "rank_DEF" not in report


# --- bonus --------------------------------------------------------------------------


def test_bonus_reports_a_rank_for_every_position_and_skips_defcon_features():
    assert bm.SPEC.rank_positions == ("GK", "DEF", "MID", "FWD")
    assert bm.SPEC.positions == ("GK", "DEF", "MID", "FWD")
    # DefCon actions exist only from 2025-26: empty in every validation round.
    assert not any("defcon" in c for c in bm.NUMERIC)


def test_bonus_model_fits_and_predicts_a_non_negative_rate():
    df = fake_features()
    df["y_bonus"] = np.minimum(df["y_goals"] * 2, 3)
    for col in bm.NUMERIC:
        if col not in df:
            df[col] = 1.0
    train, check = split(prepare(df), VALIDATION_ROUNDS[1])
    pred = bm.BonusModel().fit(train).predict_if_plays(check)
    assert (pred >= 0).all()
    assert np.corrcoef(pred, check["x_l5_goals_p90"])[0, 1] > 0.5
