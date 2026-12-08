"""Tests for history.py: cleaning past seasons into one table.

The inputs are tiny hand-made tables shaped like the real vaastav files:
an "old" season (2019-20: no team/xG/DefCon columns, odd gameweek numbers)
and a "new" one (2025-26: everything present). No internet is needed; the
download step gets a fake function. Run with:  uv run pytest
"""

import io

import duckdb
import pandas as pd
import pytest

from fpl_copilot.history import (
    OUTPUT_COLUMNS,
    clean_season,
    drop_duplicate_appearances,
    load_history,
    normalise_gameweeks,
    season_start_year,
    validate_history,
)

# --- Hand-made inputs ---------------------------------------------------------


@pytest.fixture
def team_names() -> pd.DataFrame:
    """master_team_list.csv: team id -> name, per season."""
    return pd.DataFrame(
        {
            "season": ["2019-20", "2019-20", "2025-26", "2025-26"],
            "team": [1, 2, 1, 2],
            "team_name": ["Arsenal", "Everton", "Arsenal", "Everton"],
        }
    )


@pytest.fixture
def players_raw() -> pd.DataFrame:
    """players_raw.csv: element 10 is a defender, 99 an assistant manager (dropped)."""
    return pd.DataFrame(
        {
            "id": [10, 20, 99],
            "code": [1010, 2020, 9999],
            "element_type": [2, 3, 5],
            "team": [2, 1, 1],
            "first_name": ["James", "Mo", "A"],
            "second_name": ["Tarkowski", "Mid", "Manager"],
            "web_name": ["Tarkowski", "Mid", "Manager"],
        }
    )


@pytest.fixture
def old_gw() -> pd.DataFrame:
    """2019-20-style merged_gw: GW 39 = round 30, plus a postponed-match placeholder."""
    return pd.DataFrame(
        {
            "name": ["James_Tarkowski_10", "James_Tarkowski_10", "Mo_Mid_20", "A_Manager_99"],
            "element": [10, 10, 20, 99],
            "GW": [29, 39, 1, 1],
            "fixture": [275, 275, 5, 5],
            "kickoff_time": ["2020-03-14T15:00:00Z", "2020-06-20T15:00:00Z"] * 2,
            "opponent_team": [1, 1, 2, 2],
            "was_home": [True, True, False, False],
            "team_h_score": [2, 2, 3, 3],
            "team_a_score": [1, 1, 0, 0],
            "minutes": [0, 90, 90, 0],
            "total_points": [0, 6, 2, 0],
            "value": [55, 55, 80, 5],
        }
    )


@pytest.fixture
def new_gw() -> pd.DataFrame:
    """2025-26-style merged_gw: has team, xG and DefCon columns."""
    return pd.DataFrame(
        {
            "name": ["James Tarkowski"],
            "element": [10],
            "team": ["Everton"],
            "GW": [3],
            "fixture": [25],
            "kickoff_time": ["2025-08-30T14:00:00Z"],
            "opponent_team": [1],
            "was_home": [False],
            "team_h_score": [1],
            "team_a_score": [1],
            "minutes": [90],
            "total_points": [4],
            "expected_goals": [0.12],
            "defensive_contribution": [11],
            "value": [57],
        }
    )


# --- Small helpers --------------------------------------------------------------


@pytest.mark.parametrize("season, year", [("2016-17", 2016), ("2025-26", 2025)])
def test_season_start_year(season, year):
    assert season_start_year(season) == year


@pytest.mark.parametrize("bad", ["2025", "2025/26", "abcd-ef"])
def test_season_start_year_rejects_bad_labels(bad):
    with pytest.raises(ValueError, match="bad season label"):
        season_start_year(bad)


@pytest.mark.parametrize(
    "season, raw, expected",
    [("2019-20", [29, 39, 47], [29, 30, 38]), ("2025-26", [29, 38], [29, 38])],
)
def test_normalise_gameweeks(season, raw, expected):
    assert normalise_gameweeks(pd.Series(raw), season).tolist() == expected


def test_drop_duplicate_appearances_keeps_the_played_match():
    df = pd.DataFrame({"element": [10, 10, 10], "fixture": [275, 275, 1], "gw": [29, 30, 1],
                       "minutes": [0, 90, 45]})  # fmt: skip
    out = drop_duplicate_appearances(df)
    assert len(out) == 2
    assert out.loc[out["fixture"] == 275, "minutes"].item() == 90


# --- clean_season ---------------------------------------------------------------


def test_clean_season_old_format(old_gw, players_raw, team_names):
    out = clean_season(old_gw, players_raw, team_names, "2019-20")

    assert list(out.columns) == OUTPUT_COLUMNS  # same shape for every season
    assert len(out) == 2  # placeholder and assistant-manager rows removed
    tark = out[out["code"] == 1010].iloc[0]
    assert tark["gw"] == 30  # GW 39 remapped
    assert tark["minutes"] == 90  # the real match, not the 0-minute placeholder
    assert tark["position"] == "DEF"
    assert tark["team"] == "Everton"  # from players_raw team id
    assert tark["opponent"] == "Arsenal"
    assert (tark["team_score"], tark["opponent_score"]) == (2, 1)  # home side
    assert tark["price"] == pytest.approx(5.5)
    assert out["expected_goals"].isna().all()  # not recorded before 2022-23
    assert out["defensive_contribution"].isna().all()


def test_clean_season_old_format_reads_team_from_the_fixture(players_raw, team_names):
    """Players who later moved clubs: players_raw has their END-of-season team.

    Fixture 7 is Arsenal (home) v Everton. Element 10 played for Arsenal here
    but is at Everton by season end; element 20 the other way round.
    """
    gw = pd.DataFrame(
        {
            "element": [10, 20], "GW": [5, 5], "fixture": [7, 7],
            "kickoff_time": ["2019-09-14T14:00:00Z"] * 2,
            "opponent_team": [2, 1], "was_home": [True, False],
            "team_h_score": [1, 1], "team_a_score": [0, 0],
            "minutes": [90, 90], "total_points": [6, 1], "value": [55, 80],
        }
    )  # fmt: skip
    out = clean_season(gw, players_raw, team_names, "2019-20").set_index("code")
    assert out.loc[1010, "team"] == "Arsenal"  # players_raw says Everton (team 2)
    assert out.loc[2020, "team"] == "Everton"  # players_raw says Arsenal (team 1)
    assert (out["team"] != out["opponent"]).all()


def test_clean_season_new_format(new_gw, players_raw, team_names):
    out = clean_season(new_gw, players_raw, team_names, "2025-26")
    row = out.iloc[0]
    assert row["team"] == "Everton"  # taken from the weekly file
    assert (row["team_score"], row["opponent_score"]) == (1, 1)  # away side
    assert row["expected_goals"] == pytest.approx(0.12)
    assert row["defensive_contribution"] == 11
    assert pd.isna(row["xp"])  # column absent in this input -> NULL, not 0


# --- validate_history (data contract) ------------------------------------------


def test_validate_history_accepts_clean_data(old_gw, players_raw, team_names):
    validate_history(clean_season(old_gw, players_raw, team_names, "2019-20"))  # no error


def test_validate_history_reports_duplicates_and_gaps(old_gw, players_raw, team_names):
    good = clean_season(old_gw, players_raw, team_names, "2019-20")
    bad = pd.concat([good, good.head(1)], ignore_index=True)
    bad.loc[0, "team"] = None
    with pytest.raises(ValueError, match=r"duplicate.*empty values in team"):
        validate_history(bad)


# --- load_history end to end, with a fake download and a temporary folder ------


def test_load_history_writes_table_and_caches(tmp_path, old_gw, new_gw, players_raw, team_names):
    def to_csv(df: pd.DataFrame) -> str:
        buffer = io.StringIO()
        df.to_csv(buffer, index=False)
        return buffer.getvalue()

    # Like the real repo: the master list lacks the newest season, which has its own teams.csv.
    recent = team_names[team_names["season"] == "2025-26"]
    files = {
        "master_team_list.csv": to_csv(team_names[team_names["season"] != "2025-26"]),
        "2019-20/gws/merged_gw.csv": to_csv(old_gw),
        "2019-20/players_raw.csv": to_csv(players_raw),
        "2025-26/gws/merged_gw.csv": to_csv(new_gw),
        "2025-26/players_raw.csv": to_csv(players_raw),
        "2025-26/teams.csv": to_csv(recent.rename(columns={"team": "id", "team_name": "name"})),
    }
    calls: list[str] = []

    def fake_download(url: str) -> str:
        calls.append(url)
        return files[url.split("/data/", 1)[1]]

    db_path = tmp_path / "test.duckdb"
    kwargs = {"seasons": ["2019-20", "2025-26"], "db_path": db_path,
              "cache_dir": tmp_path / "raw", "download": fake_download}  # fmt: skip
    load_history(**kwargs)
    assert len(calls) == 6  # every file downloaded once

    load_history(**kwargs)
    assert len(calls) == 6  # second run reads the cache: no new downloads

    with duckdb.connect(str(db_path)) as con:
        counts = dict(con.execute("SELECT season, count(*) FROM history_gw GROUP BY 1").fetchall())
    assert counts == {"2019-20": 2, "2025-26": 1}


@pytest.mark.online
def test_repo_still_has_expected_columns():
    """Smoke test against the real repo (run manually: uv run pytest -m online)."""
    from fpl_copilot.fpl_api import get_text
    from fpl_copilot.history import REPO_URL

    header = get_text(REPO_URL + "2025-26/gws/merged_gw.csv", "latin-1").splitlines()[0]
    for col in ["element", "fixture", "GW", "minutes", "defensive_contribution"]:
        assert col in header.split(",")
