"""Tests for features.py: rolling features that only use what was known before the deadline.

Each test builds a tiny hand-made `all_gw` table in an in-memory DuckDB,
runs the real feature query on it, and checks a few numbers by hand.
No internet needed. Run with:  uv run pytest
"""

from datetime import UTC, datetime, timedelta

import duckdb
import pandas as pd
import pytest

from fpl_copilot.features import build_features, features_sql, validate_features


def row(code: int, gw: int, **overrides) -> dict:
    """One player-match row with the columns the feature query reads.

    Defaults: season 2025-26, team A at home to B in fixture `gw`, a 1-0
    win, 90 minutes, no goals.
    """
    season_start = overrides.pop("season_start", 2025)
    base = {
        "season": f"{season_start}-{(season_start + 1) % 100:02d}",
        "season_start": season_start, "gw": gw, "fixture": gw,
        "kickoff_time": datetime(season_start, 8, 15, tzinfo=UTC) + timedelta(weeks=gw),
        "code": code, "element": code, "web_name": f"P{code}", "position": "MID",
        "team": "A", "opponent": "B", "was_home": True, "team_score": 1, "opponent_score": 0,
        "minutes": 90, "total_points": 2, "goals_scored": 0, "assists": 0, "clean_sheets": 1,
        "goals_conceded": 0, "saves": 0, "bonus": 0, "bps": 10, "threat": 0.0,
        "creativity": 0.0, "expected_goals": 0.0, "expected_assists": 0.0,
        "defensive_contribution": 0,
    }  # fmt: skip
    return {**base, **overrides}


def build(rows: list[dict]) -> pd.DataFrame:
    """Run the feature query on `rows` and return the result, one row per player-match."""
    con = duckdb.connect()
    con.register("all_gw", pd.DataFrame(rows))
    return con.execute(features_sql("all_gw")).df()


def at(features: pd.DataFrame, code: int, gw: int, season: str = "2025-26") -> pd.Series:
    """The single feature row for one player in one gameweek."""
    match = features[(features.code == code) & (features.gw == gw) & (features.season == season)]
    assert len(match) == 1
    return match.iloc[0]


# --- The no-peeking rule -------------------------------------------------------


def test_first_gameweek_has_no_history():
    f = build([row(1, gw=1, goals_scored=1)])
    first = at(f, 1, 1)
    assert first.x_l5_matches == 0
    assert pd.isna(first.x_l5_minutes)
    assert first.y_goals == 1  # the target is this match's own result


def test_features_use_only_earlier_gameweeks():
    f = build([row(1, 1, minutes=90), row(1, 2, minutes=30), row(1, 3, minutes=0)])
    third = at(f, 1, 3)
    assert third.x_l5_matches == 2
    assert third.x_l5_minutes == pytest.approx(60.0)  # (90 + 30) / 2, gw3 itself excluded
    assert third.x_l5_played_60 == pytest.approx(0.5)


def test_window_drops_old_gameweeks():
    f = build([row(1, gw, total_points=10 if gw == 1 else 2) for gw in range(1, 8)])
    assert at(f, 1, 6).x_l5_points == pytest.approx((10 + 2 * 4) / 5)  # gw1-5
    assert at(f, 1, 7).x_l5_points == pytest.approx(2.0)  # gw2-6: the 10 from gw1 is gone


def test_double_gameweek_matches_do_not_see_each_other():
    rows = [
        row(1, 1, goals_scored=0),
        row(1, 2, fixture=20, goals_scored=3),  # first match of a double gameweek
        row(1, 2, fixture=21, goals_scored=0),
    ]
    f = build(rows)
    dgw = f[f.gw == 2]
    assert (dgw.x_matches_in_gw == 2).all()
    assert (dgw.x_l5_matches == 1).all()  # only gw1, not the other gw2 match
    assert (dgw.x_l5_goals_p90 == 0).all()


def test_changing_a_result_never_changes_earlier_features():
    rows = [row(1, gw) for gw in range(1, 6)]
    before = build(rows)
    rows[3] = row(1, 4, goals_scored=5, total_points=30)  # rewrite gw4's result
    after = build(rows)
    features = [c for c in before.columns if c.startswith("x_")]
    early = before.gw <= 4
    pd.testing.assert_frame_equal(before.loc[early, features], after.loc[early, features])
    assert not before.loc[before.gw == 5, features].equals(after.loc[after.gw == 5, features])


def test_new_season_sees_end_of_last_season_but_not_older_ones():
    rows = [row(1, 37, season_start=2023, total_points=10)]  # two seasons back
    rows += [row(1, 38, season_start=2024, total_points=6)]  # last match of last season
    rows += [row(1, 1, season_start=2025)]
    first = at(build(rows), 1, 1)
    assert first.x_l5_matches == 1
    assert first.x_l5_points == pytest.approx(6.0)


def test_last_gameweek_sees_only_the_gameweek_before():
    f = build([row(1, 1, minutes=90), row(1, 2, minutes=20), row(1, 3)])
    third = at(f, 1, 3)
    assert third.x_l1_matches == 1
    assert third.x_l1_minutes == pytest.approx(20.0)  # gw2 only, not gw1's 90
    assert third.x_l1_played_60 == 0


def test_last_gameweek_after_a_blank_or_a_double():
    blank = build([row(1, 1), row(1, 3)])  # the team had no match in gw2
    after_blank = at(blank, 1, 3)
    assert after_blank.x_l1_matches == 0
    assert pd.isna(after_blank.x_l1_minutes)

    rows = [row(1, 1, fixture=10, minutes=90), row(1, 1, fixture=11, minutes=30), row(1, 2)]
    after_double = at(build(rows), 1, 2)
    assert after_double.x_l1_matches == 2
    assert after_double.x_l1_minutes == pytest.approx(60.0)  # (90 + 30) / 2
    assert after_double.x_l1_played_60 == pytest.approx(0.5)


def test_last_gameweek_of_a_new_season_is_last_seasons_gw38():
    rows = [row(1, 38, season_start=2024, minutes=90), row(1, 1, season_start=2025)]
    assert at(build(rows), 1, 1).x_l1_minutes == pytest.approx(90.0)


# --- Rates and component definitions ----------------------------------------------


def test_per_90_needs_at_least_90_minutes():
    short = build([row(1, 1, minutes=10, goals_scored=1), row(1, 2)])
    assert pd.isna(at(short, 1, 2).x_l5_goals_p90)  # not "9 goals per 90"

    full = build([row(1, 1, minutes=90, goals_scored=1), row(1, 2, minutes=90), row(1, 3)])
    assert at(full, 1, 3).x_l5_goals_p90 == pytest.approx(0.5)


def test_defcon_hit_uses_position_thresholds():
    rows = [
        row(1, 1, position="DEF", defensive_contribution=10),
        row(2, 1, position="MID", defensive_contribution=10),
        row(3, 1, position="MID", defensive_contribution=12),
        row(4, 1, position="GK", defensive_contribution=15),
    ]
    hits = build(rows).set_index("code")["y_defcon_hit"]
    assert hits[1] == 1 and hits[2] == 0 and hits[3] == 1
    assert pd.isna(hits[4])  # goalkeepers can't earn DefCon points


def test_defcon_rate_counts_only_60_minute_matches():
    rows = [
        row(1, 1, position="DEF", defensive_contribution=11),
        row(1, 2, position="DEF", minutes=20, defensive_contribution=2),  # cameo: ignored
        row(1, 3, position="DEF"),
    ]
    assert at(build(rows), 1, 3).x_l5_defcon_hit_rate == pytest.approx(1.0)


def test_team_and_opponent_strength_from_earlier_results():
    rows = []
    for gw, (a_goals, b_goals, a_xg, b_xg) in enumerate([(2, 0, 1.5, 0.5), (0, 1, 0.7, 1.1)], 1):
        a = {"team_score": a_goals, "opponent_score": b_goals}
        b = {"team_score": b_goals, "opponent_score": a_goals}
        rows.append(row(1, gw, expected_goals=a_xg, **a))
        rows.append(row(2, gw, team="B", opponent="A", was_home=False, expected_goals=b_xg, **b))
    rows += [row(1, 3), row(2, 3, team="B", opponent="A", was_home=False)]
    third = at(build(rows), 1, 3)  # player 1 plays for A
    assert third.x_team_gf == pytest.approx(1.0)  # (2 + 0) / 2
    assert third.x_team_xg_for == pytest.approx(1.1)  # (1.5 + 0.7) / 2
    assert third.x_team_xg_against == pytest.approx(0.8)  # (0.5 + 1.1) / 2
    assert third.x_team_clean_sheet == pytest.approx(0.5)
    assert third.x_opp_gf == pytest.approx(0.5)  # B scored 0 then 1


# --- Contract and saving -------------------------------------------------------------


def test_validate_features_rejects_duplicate_rows():
    f = build([row(1, 1), row(1, 2)])
    with pytest.raises(ValueError, match="duplicate"):
        validate_features(pd.concat([f, f.iloc[[0]]]))


def test_build_features_saves_table():
    con = duckdb.connect()
    con.register("all_gw", pd.DataFrame([row(1, 1), row(1, 2)]))
    build_features(con, source="all_gw")
    assert con.execute("SELECT count(*) FROM features").fetchone()[0] == 2


def test_team_conceded_counts_the_whole_match_not_the_players_minutes():
    # A sub on for the last 20 minutes was on the pitch for none of the 2 goals.
    f = build([row(1, 1, minutes=20, opponent_score=2, goals_conceded=0)])
    assert at(f, 1, 1).y_conceded == 0
    assert at(f, 1, 1).y_team_conceded == 2
