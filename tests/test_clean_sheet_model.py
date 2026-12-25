"""Tests for the per-team clean-sheet / goals-conceded model.

Small made-up tables only: no database, no internet.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

from fpl_copilot import clean_sheet_model as csm
from fpl_copilot.evaluation import VALIDATION_ROUNDS, split


def fake_players(seed: int = 0) -> pd.DataFrame:
    """Player rows, 3 per team-fixture; leakier opponents' attacks score more."""
    rng = np.random.default_rng(seed)
    frames = []
    for season in ["2016-17", "2022-23", "2023-24", "2024-25"]:
        n = 300  # team-fixtures
        attack = rng.uniform(0.5, 2.5, n)  # opponent's goals per match lately
        teams = pd.DataFrame({"season": season, "fixture": np.arange(n), "team": "A", "gw": 1})
        for col in csm.TEAM_FEATURES:
            teams[col] = rng.uniform(0, 2, n)
        teams["x_opp_gf"] = attack
        teams["x_was_home"] = rng.integers(0, 2, n).astype(bool)
        teams[csm.TARGET] = rng.poisson(attack)
        frames.append(teams.loc[teams.index.repeat(3)].assign(code=lambda d: range(len(d))))
    return pd.concat(frames, ignore_index=True)


def test_team_rows_keeps_one_row_per_team_and_fixture():
    t = csm.team_rows(fake_players())
    assert not t.duplicated(csm.TEAM_KEY).any()
    assert len(t) == 4 * 300


def test_clean_sheet_is_the_poisson_chance_of_zero():
    assert csm.p_clean_sheet(np.array([0.0, 1.0, 2.0])).tolist() == pytest.approx(
        [1.0, np.exp(-1), np.exp(-2)]
    )


@pytest.mark.parametrize("lam", [0.3, 1.0, 2.5])
def test_conceded_penalty_matches_the_definition(lam):
    # E[floor(G/2)] for G ~ Poisson(lam), summed far enough out by hand.
    k = np.arange(60)
    expected = (poisson.pmf(k, lam) * (k // 2)).sum()
    assert csm.expected_conceded_penalty(np.array([lam]))[0] == pytest.approx(expected)


def test_no_goals_expected_means_no_penalty_and_a_sure_clean_sheet():
    assert csm.expected_conceded_penalty(np.array([0.0]))[0] == pytest.approx(0.0)


@pytest.mark.parametrize("kind", ["poisson", "hgb"])
def test_model_expects_more_goals_against_stronger_attacks(kind):
    teams = csm.team_rows(fake_players())
    train, check = split(teams, VALIDATION_ROUNDS[1])
    lam = csm.CleanSheetModel(kind).fit(train).predict_lambda(check)
    assert (lam > 0).all()
    assert np.corrcoef(lam, check["x_opp_gf"])[0, 1] > 0.5  # noise alone gives ~0


def test_baseline_falls_back_to_training_average_without_history():
    teams = csm.team_rows(fake_players())
    train, check = split(teams, VALIDATION_ROUNDS[1])
    check = check.copy()
    check.loc[check.index[0], ["x_team_ga", "x_team_clean_sheet"]] = np.nan
    assert csm.baseline_lambda(check, train)[0] == pytest.approx(train[csm.TARGET].mean())
    assert 0 < csm.baseline_p_clean_sheet(check, train)[0] < 1
