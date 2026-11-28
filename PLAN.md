# FPL Copilot: project plan

A personal, local app. It predicts FPL points for team **417642**, suggests
transfers and a captain, explains each suggestion, and answers questions in
plain English. (Team "Take it Eze": 630 points and an overall rank of
about 1.53M after gameweek 10.)

**Constraints:** 2–3 hours a week, no deadline, runs on the laptop only, a
minimal app layer so the effort goes into ML/AI, and an LLM through a paid
API at a few € a month.

**Runs on demand only.** Nothing is scheduled. Data refresh, predictions and
LLM calls happen only when you click a button in the app ("Update
recommendations") or run a command. A week or two without opening the app
costs nothing.

## Working agreements

- **Learning first.** Every step is explained in plain language, without
  software-engineering jargon. When a term is unavoidable, it gets a
  one-line explanation the first time it appears.
- **Readable code.** Each module starts with a short "what this file does"
  docstring. Every function has type hints and a docstring. Comments
  explain *why*. You should be able to review the code without asking
  follow-up questions.
- **Personal GitHub only.** This laptop's global git identity is the Game
  Lounge one. The repo uses a per-repo personal identity, and
  `ai_engineering_skill/git/templates/check_identity.ps1` runs before
  creating branches, committing for the first time, or pushing.

## Stack (and why)

| Layer | Choice | Why |
|---|---|---|
| Data | FPL public API only (`bootstrap-static`, `fixtures`, `element-summary/{id}`, `event/{gw}/live`, `entry/417642/...`). No community data source. | Free, official, and already proven in `ati_fpl_analysis/`. `element-summary` returns past-season totals per player (`history_past`), so history comes from the API itself. See "Data sources" below for what it does and doesn't cover. |
| Storage | **DuckDB**, a single file | SQL plus pandas, with no server to run. Fits analytics workloads. |
| ML | scikit-learn, HistGradientBoosting (LightGBM optional), SHAP, PuLP | The supervised-learning skill covers most of this. |
| App | **Streamlit** | Dashboards in pure Python with almost no front-end code. |
| LLM | **Claude Haiku 5.5** via API, with tool use | $0.10 per million input tokens and $2.50 per million output tokens. 50 questions a month is well under €1. Tool use keeps answers grounded in your data. |
| Tracking | MLflow, run locally | Lets you compare model versions week over week. |
| Tooling | git, `uv` or venv, pytest, ruff | Covered by the `software-engineering` and `git` sub-skills (ready), and python-testing later. |

## Data sources: what the FPL API gives us

| Need | Endpoint | Granularity |
|---|---|---|
| Players, teams, prices, gameweek calendar | `bootstrap-static/` | current snapshot |
| All 380 matches, difficulty ratings | `fixtures/` | per match |
| A player's matches this season | `element-summary/{id}/` → `history` | **per gameweek**, current season |
| A player's earlier seasons | `element-summary/{id}/` → `history_past` | **per season totals** (no per-gameweek split) |
| Everyone's stats for one gameweek | `event/{gw}/live/` | per gameweek, current season |
| My squad, bank, transfers | `entry/417642/event/{gw}/picks/`, `.../history/`, `.../transfers/` | per gameweek |

What this means for the model: per-gameweek training rows come from the
current season only (about 700 players × gameweeks played so far, growing
every week). Past seasons arrive as season totals, which work well as
"prior" features: last season's points per 90 minutes, xG per 90, and minutes
share. Each refresh also saves a dated snapshot, so we build our own
gameweek-by-gameweek history (prices, ownership, our predictions) over time.

## Lessons from `ati_fpl_analysis/` (the earlier notebooks)

- Proven: the endpoint list (`FPL-endpoints.csv`), a robust `load_data()`
  helper, and a loop over `element-summary` for all players (about 2,000
  season rows saved to `player_data.csv`).
- Player `id` changes every season. `code` (`element_code` in `history_past`)
  is the stable key across seasons, so join on it.
- Fix next time. A random `train_test_split` on season rows lets the model
  see the same player's other seasons, which leaks information; split by
  season or gameweek instead. The Ridge/Lasso loops picked the *lowest* R²
  (`best_r2 = np.inf` with `<`), measured on the full dataset including
  training rows. Feature selection was fit outside the cross-validation.
- The folder holds a 670 MB `.venv`. It must never go into git.

## Phases

At 2–3 hours a week, each phase is about 2–4 weeks. Every phase ends with
something visible in the app.

| # | Phase | You build | Sub-skill to use | Skill status |
|---|---|---|---|---|
| 0 | Skeleton | A git repo (personal identity), project layout, `ingest.py` that loads the API (`bootstrap-static`, `fixtures`, your current-gameweek picks) into DuckDB, and a first Streamlit page showing your squad with an "Update data" button | git, software-engineering | ready |
| 1 | Data layer | Per-player gameweek history and past-season totals from `element-summary` (cached, with polite rate limits), dated snapshots on each refresh, a feature table (form, minutes, xG/xA, fixture difficulty, home/away, price, last-season per-90 priors), and tests for ingestion | python_testing | to build |
| 2 | **Points model** | Predict next-gameweek points (regression) and start probability (classification), with a time-based split by gameweek. The baseline is a player's last-5-gameweek average. | **supervised-learning** | ready |
| 3 | Decisions | Expected points = predicted points × start probability. Add captain pick, best 1–2 transfers within budget and the 3-players-per-club limit (PuLP), and a plan for the next 3 gameweeks. | supervised-learning + best-practices | ready |
| 4 | Explain | SHAP "why this player" waterfall plots, plus global feature importance in the dashboard | explainable_ai | to build |
| 5 | Discover | Player archetypes (clustering on per-90 stats), a "similar but cheaper" search, and PCA maps | unsupervised_learning | to build |
| 6 | Ask | A chat tab where Haiku answers questions like "best defenders under £5m for gameweeks 12–14" by calling tools that query DuckDB and the model | intro_to_llms, hugging_face, working_with_llama | to build |
| 7 | Operate | One "Update recommendations" button: refresh data → retrain only if a new gameweek has finished → predict. No scheduler. Plus MLflow runs, a "predicted vs actual" page, and drift checks | ml_ops | to build |
| 8 | Optional | A sequence model (PyTorch) on player gameweek histories, measured against the boosting model. It may well not beat boosting, and finding that out is part of the lesson. | deep_learning_pytorch, intermediate_deep_learning | to build |

**Build each sub-skill just before its phase.** This spreads the cost at
about €1–1.5 per course, following the recipe in `ai_engineering_skill/`.

## Phase 2 in detail (first ML milestone)

- **One row** is a (player, gameweek) pair. The **target** is the points
  scored in gameweek t+1.
- **Features:** use only information known before the deadline. Examples:
  rolling 3/5-gameweek points, minutes, xG, xA and bonus points; fixture
  difficulty; home/away; price; ownership changes.
- **Split:** train on current-season gameweeks before t (past seasons enter
  as per-player prior features, not as rows), and validate with
  `TimeSeriesSplit` by gameweek. Never shuffle. Early in a season there are
  few rows, so expect the baseline to be hard to beat until about gameweek 8–10.
- **Metrics:** MAE, plus **Spearman rank correlation** within each
  position. FPL decisions are about ranking players, not exact points.
- **Model ladder:** last-5 average baseline, then Ridge, then
  HistGradientBoosting.
- **Known challenge:** points are zero-inflated and noisy, because many
  players score 1–2. Expect modest R². Beating the baseline on rank
  correlation is the real goal.

## Definition of done for the first usable version (end of phase 3)

Before each deadline, open the app and see:
1. Your squad.
2. Predicted points for every player.
3. A suggested captain.
4. The best transfer.

After the gameweek finishes, the app shows how its predictions compared
with the actual results.
