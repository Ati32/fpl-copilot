# FPL Copilot

A personal, local Fantasy Premier League assistant (Streamlit + DuckDB).
It runs only when you open it, with no background jobs and no hosting.
The plan and its phases are in [PLAN.md](PLAN.md).

## Run it

Needs [uv](https://docs.astral.sh/uv/) (`pip install --user uv`, then use `python -m uv` if `uv` isn't on PATH).

```powershell
uv sync                          # create .venv and install the exact locked versions
uv run streamlit run app.py      # open the app, then press "Update data"
```

Refresh from the terminal instead: `uv run python -m fpl_copilot.ingest`
(each refresh also saves today's price/ownership snapshot)

Load past seasons (once; about 1–2 minutes the first time, then read from
`data/raw/vaastav/`): `uv run python -m fpl_copilot.history`

Load this season's per-match rows (about 6 minutes; skipped automatically
when no new match has finished, `--force` to reload anyway):
`uv run python -m fpl_copilot.current_season`
(rebuilds the feature table afterwards). The "Update data" button does
not run this yet, so run it after each gameweek finishes.

Rebuild only the feature table (about 5 seconds):
`uv run python -m fpl_copilot.features`

Look inside the database in your browser (read-only; close it before
running a loader): `uv run python -m fpl_copilot.db_ui`

## Develop

```powershell
uv run pytest                    # tests (no internet needed)
uv run pytest -m online          # the few tests that check the real data sources
uv run ruff check --fix .        # style and likely-bug check
uv run ruff format .             # auto-format
```

## Layout

| Path | What |
|---|---|
| `app.py` | Streamlit page(s): display only |
| `src/fpl_copilot/config.py` | settings: team ID, DB path, API address |
| `src/fpl_copilot/fpl_api.py` | the one place that calls the FPL API |
| `src/fpl_copilot/ingest.py` | API → DuckDB (`data/fpl.duckdb`) |
| `src/fpl_copilot/history.py` | past seasons (vaastav GitHub repo) → DuckDB `history_gw` |
| `src/fpl_copilot/current_season.py` | this season's matches (FPL API) → DuckDB `current_gw` |
| `src/fpl_copilot/snapshots.py` | dated daily copies of prices, ownership, news, team strength |
| `src/fpl_copilot/features.py` | `all_gw` → `features`: what was known before each deadline |
| `src/fpl_copilot/db_ui.py` | opens the database in DuckDB's browser UI, read-only |
| `src/fpl_copilot/queries.py` | SQL the app reads with |
| `tests/` | pytest tests |
| `data/` | the database (not in git) |
| `ati_fpl_analysis/` | earlier notebooks (not in git) |

## Database tables

`players`, `teams`, `positions`, `gameweeks`, `fixtures` (replaced on each
refresh); `my_picks`, `my_gameweek` (one set per gameweek, kept);
`refresh_log` (one row per refresh). Money columns are in tenths of a
million (`now_cost` 105 = £10.5m).

`history_gw`: one row per player per match, 2016-17 to 2025-26 (about
250k rows), key (season, code, fixture). Stats a season didn't record are
NULL: xG from 2022-23, DefCon from 2025-26. Here `price` is already in £m (5.5).

`current_gw`: the same columns for the current season, finished matches only
(`current_gw_log` records each load). `all_gw` is a view that stacks both
tables. Models and features read from it.

`player_snapshots`, `team_snapshots`: one copy per day of the values the
API only shows "as of now" (price, ownership, transfers, injury status and
news, form, set-piece order, team strength), key (season, snapshot_date,
gameweek): a refresh before and after a deadline on the same day are both kept.
History starts on 2026-12-08, the first snapshot.

`features`: one row per player per match, key (season, code, fixture).
`x_` columns use only gameweeks before that match's gameweek (rolling
windows over the last 5 and 10 gameweeks, team strength over 10), `y_`
columns are the match's actual outcomes per scoring component. See the
docstring of `features.py` for the full list and the no-peeking rule.
