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

## Develop

```powershell
uv run pytest                    # tests (no internet needed)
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
| `src/fpl_copilot/queries.py` | SQL the app reads with |
| `tests/` | pytest tests |
| `data/` | the database (not in git) |
| `ati_fpl_analysis/` | earlier notebooks (not in git) |

## Database tables

`players`, `teams`, `positions`, `gameweeks`, `fixtures` (replaced on each
refresh); `my_picks`, `my_gameweek` (one set per gameweek, kept);
`refresh_log` (one row per refresh). Money columns are in tenths of a
million (`now_cost` 105 = £10.5m).
