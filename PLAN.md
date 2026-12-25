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
| Data | **FPL public API** for the current season, your team and upcoming fixtures. **vaastav/Fantasy-Premier-League** (GitHub) for past seasons, downloaded once. | The API is free, official, and already proven in `ati_fpl_analysis/`, but it gives only season totals for past years. The vaastav repo has the same per-gameweek rows for every season since 2016-17, which gives a points model about 10× more training rows. Decision changed 2026-11-29 (was "FPL API only"). See "Data sources" below. |
| Storage | **DuckDB**, a single file | SQL plus pandas, with no server to run. Fits analytics workloads. |
| ML | scikit-learn, HistGradientBoosting (LightGBM optional), SHAP, PuLP | The supervised-learning skill covers most of this. |
| App | **Streamlit** | Dashboards in pure Python with almost no front-end code. |
| LLM | **Claude Haiku 5.5** via API, with tool use | $0.10 per million input tokens and $2.50 per million output tokens. 50 questions a month is well under €1. Tool use keeps answers grounded in your data. |
| Tracking | MLflow, run locally | Lets you compare model versions week over week. |
| Tooling | git, `uv` or venv, pytest, ruff | Covered by the `software-engineering` and `git` sub-skills (ready), and python-testing later. |

## Data sources

Two sources, each with its own job:

| Source | Used for | Refreshed |
|---|---|---|
| FPL API | Current season (per gameweek), prices, your squad, upcoming fixtures | When you click "Update data" |
| vaastav repo | Finished seasons 2016-17 to 2025-26 (per gameweek), for training | Once. Finished seasons never change, so it's downloaded once and kept in DuckDB. |

The two use the same row structure (one row per player per match), so
they stack into one table. Players are linked across seasons with `code`,
FPL's stable player ID, which exists in both sources. The per-season `id`
changes every year.

### Historical data (vaastav repo): what each season has

Measured on 2026-11-29. Each season has about 22–30k player-gameweek rows
and 670–840 players.

| Columns | Seasons | How we use them |
|---|---|---|
| Points, minutes, goals, assists, clean sheets, goals conceded, saves, bonus, BPS, ICT, cards, opponent, home/away, kickoff, price, ownership, transfers, final score | all (2016-17 onwards) | Core features and targets |
| xG, xA, xGI, xGC, starts, FPL's own `xP` | 2022-23 onwards | xG/xA as **features** for the goals and assists model. `xP` is a benchmark to beat, never a feature. |
| Tackles, clearances/blocks/interceptions, recoveries, `defensive_contribution` | 2016-17 to 2018-19, and 2025-26 onwards | DefCon model, **2025-26 onwards only** (see below) |
| Team and position in the weekly file | 2020-21 onwards | Earlier seasons get them by joining `players_raw.csv` (team, position, `code`) and `master_team_list.csv` (team names) |

Quirks to handle in the loader: the files need latin-1 encoding, 2019-20
gameweeks run up to 47 (the COVID restart), and the scoring rules differ
between seasons (DefCon points started in 2025-26).

### Live data (FPL API)

| Need | Endpoint | Granularity |
|---|---|---|
| Players, teams, prices, gameweek calendar | `bootstrap-static/` | current snapshot |
| All 380 matches, difficulty ratings | `fixtures/` | per match |
| A player's matches this season | `element-summary/{id}/` → `history` | **per gameweek**, current season |
| A player's earlier seasons | `element-summary/{id}/` → `history_past` | **per season totals** (no per-gameweek split) |
| Everyone's stats for one gameweek | `event/{gw}/live/` | per gameweek, current season |
| My squad, bank, transfers | `entry/417642/event/{gw}/picks/`, `.../history/`, `.../transfers/` | per gameweek |

The API's per-gameweek `history` covers the current season. Past seasons
come from the vaastav repo instead of `history_past`. Each refresh also
saves a dated snapshot, so we build our own gameweek-by-gameweek history
of prices, ownership and our predictions over time.

## Modelling decisions (agreed 2026-11-29)

- **One model per scoring component, not one model for total points.**
  Each component trains on the seasons where its data exists. The parts
  are then combined with the *current* scoring rules. When FPL changes the
  rules, we change the multipliers instead of retraining. Each prediction
  splits into parts, e.g. "3.1 expected points, 1.2 of them from DefCon".
- **DefCon is modelled from 2025-26 onwards only.** A player's DefCon hit
  rate is very stable within a season. In 2025-26 (games with 60+ minutes)
  the correlation between the first and second half of the season was
  0.74 (MID 0.82, DEF 0.67), against 0.30 for goals. So a simple model on a
  short history should work. Hit rates per full game: DEF 27%, MID 18%,
  FWD 1%.
- **Not used for DefCon** (parked, may revisit if the DefCon model turns out weak):
  - the 2016-17 to 2018-19 defensive stats. They're too old: most of those
    players have retired or changed level since.
  - scraping 2019-20 to 2024-25 defensive stats from an external site.
  - estimating old DefCon from BPS or influence.
- **xG is kept as a feature.** It doesn't score points itself, but recent
  xG predicts future goals better than recent goals do. Seasons before
  2022-23 have no xG. The goals model uses it where it exists and falls back
  to shots/threat-style features before that.
- **No price in the points model.** Price changes meaning across eras and
  after standout seasons. Centre-backs like Tarkowski were re-priced
  upwards when DefCon arrived. Cole Palmer stayed expensive after one big
  season that his later points didn't justify. The model predicts points
  from performance only. Price is used afterwards, for points per million,
  transfers and the budget. If the market misprices a player, they show
  up as a value pick.
- **Missing data:** tree models (HistGradientBoosting) can handle missing
  values natively. Here, though, "missing" just means "older season", so
  the per-component design is used instead of relying on that.

## Lessons from `ati_fpl_analysis/` (the earlier notebooks)

- Proven: the endpoint list (`FPL-endpoints.csv`), a robust `load_data()`
  helper, and a loop over `element-summary` for all players (about 2,000
  season rows saved to `player_data.csv`).
- Player `id` changes every season. `code` (`element_code` in `history_past`,
  `code` in vaastav's `players_raw.csv`) is the stable key across seasons,
  so join on it.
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
| 1 | Data layer | (a) One-off load of the vaastav seasons 2016-17 to 2025-26 into DuckDB (`history.py`), cleaned to a single schema keyed on `code`. (b) Current-season gameweek rows from the API (`element-summary` or `event/{gw}/live`, cached, with polite rate limits) in the same schema. (c) Dated snapshots on each refresh. (d) A feature table built only from information known before each deadline: rolling minutes, goals, assists, xG/xA, DefCon count, bonus, team and opponent strength, home/away. (e) Tests for all of it. | python_testing | ready |
| 2 | **Points model** | One model per scoring component (see "Phase 2 in detail"), with a time-based split. The baseline is a player's last-5-gameweek average points. | **supervised-learning** | ready |
| 3 | Decisions | Combine the components into expected points with the current scoring rules. Add captain pick, best 1–2 transfers within budget and the 3-players-per-club limit (PuLP), points per million, and a plan for the next 3 gameweeks. | supervised-learning + best-practices | ready |
| 4 | Explain | SHAP "why this player" waterfall plots, plus global feature importance in the dashboard | explainable_ai | to build |
| 5 | Discover | Player archetypes (clustering on per-90 stats), a "similar but cheaper" search, and PCA maps | unsupervised_learning | to build |
| 6 | Ask | A chat tab where Haiku answers questions like "best defenders under £5m for gameweeks 12–14" by calling tools that query DuckDB and the model | intro_to_llms, hugging_face, working_with_llama | to build |
| 7 | Operate | One "Update recommendations" button: refresh data → retrain only if a new gameweek has finished → predict. No scheduler. Plus MLflow runs, a "predicted vs actual" page, and drift checks | ml_ops | to build |
| 8 | Optional | A sequence model (PyTorch) on player gameweek histories, measured against the boosting model. It may well not beat boosting, and finding that out is part of the lesson. | deep_learning_pytorch, intermediate_deep_learning | to build |

**Progress (2026-11-29):** Phase 0 done. Phase 1 started on branch
`phase-1-data`: the python-testing sub-skill is built, and step (a), the
historical load, is done (`history.py`, 253,509 rows across 10 seasons,
validated). Step (b) is done: `current_season.py` loads this season into
`current_gw` with the same columns, and the `all_gw` view stacks both.
The load is skipped when no new match has finished.

**Progress (2026-12-08):** Step (c) is done: `snapshots.py` adds
`player_snapshots` (price, ownership, transfers, availability and news,
form, FPL's `ep_next`, set-piece order) and `team_snapshots` (FPL strength
ratings). They are keyed on (season, snapshot_date) with one snapshot per
UTC day, and saved by every "Update data" refresh in the same transaction,
so no extra API calls. The first snapshot was taken 2026-12-08 (GW14, 679
players); there is no history before that date. Finding for step (d): in
2026-27 the API sends `strength_attack/defence_*` as 0 and
`strength_overall_*` only on a 1-5 scale, so the feature table should get
team and opponent strength from our own results and xG, not from FPL's
ratings.

**Progress (2026-12-08, later):** Step (d) is done: `features.py` builds
`features` (260,745 rows, one per player-match, 48 `x_` features plus
`y_` targets per scoring component). Rolling windows count gameweeks,
not matches, and stop one gameweek short, so double-gameweek matches
never see each other. They run on one continuous gameweek scale across
seasons. Families: player volume and points (last 5 and 10 gameweeks),
per-90 rates (NULL under 90 minutes), DefCon and clean-sheet rates per
60-minute match, and team/opponent goals and xG for and against over the
last 10 gameweeks. The table is rebuilt after every current-season load.
First checks (2023-24 on, Spearman): last-5 points vs points 0.69;
attackers' xG per 90 vs goals 0.24 against goals per 90 0.18;
DefCon hit rate 0.27. Tests for (c) and (d) are written (42 pass), so
step (e) shrinks to the end-of-phase review: tag `phase-1-done`.
Ideas parked for Phase 2: previous-season per-90 as a separate feature,
shrinking per-90 rates for low-minute players instead of NULL, and
prediction rows for upcoming fixtures (Phase 3).

**Phase 1 review (2026-12-08).** 45 tests pass, coverage 84% (Phase 1
modules 87-100%), the online source check passes, and no data or secrets
are in git. An independent code review found one serious bug, now fixed:
- *Fixed:* before 2020-21 a player's team came from players_raw, which
  holds the team at season END. Players who moved in January were put in
  their new club for earlier matches, so 2016-17 to 2019-20 had up to 58
  "matches" per team instead of 38, and team/opponent features were wrong
  for those seasons. The team is now read from the fixture itself; every
  season has 38 matches per team.
- *Fixed:* a new season would have silently replaced the old one in
  `current_gw`. The load now stops with instructions if the finished season
  isn't in `history_gw` yet (next due: August 2027).
- *Fixed:* a refresh after a deadline overwrote that day's pre-deadline
  snapshot. Snapshots are now one per day *and* gameweek.
- *Fixed:* reloading history now rebuilds `features` too.
- *Parked:* FPL's after-the-fact corrections (bonus, assists) are only
  picked up at the next load with a new finished match (`--force` works
  meanwhile). Prediction rows for upcoming fixtures, including a correct
  double-gameweek count mid-gameweek, come in Phase 3. Team names differ
  between vaastav and the API for some promoted clubs ("Hull" vs "Hull
  City"); harmless while those seasons aren't back to back.

**Build each sub-skill just before its phase.** This spreads the cost at
about €1–1.5 per course, following the recipe in `ai_engineering_skill/`.

## Phase 2 in detail (first ML milestone)

- **One row** is a (player, gameweek) pair. Each component predicts that
  player's outcome in the next gameweek.
- **Components and their training data:**

  | Component | Predicts | Trained on |
  |---|---|---|
  | Minutes | P(plays), P(60+ minutes) | all seasons |
  | Goals | expected goals scored | all seasons; xG/xA features from 2022-23 |
  | Assists | expected assists | all seasons; xG/xA features from 2022-23 |
  | Clean sheets / goals conceded | per team, per fixture | all seasons |
  | DefCon | P(hits 10 CBIT for DEF, 12 CBIRT for MID/FWD) | 2025-26 onwards |
  | Bonus | expected bonus points | all seasons |
  | Saves (GK) | expected saves | all seasons |

  Expected points = appearance points from the minutes model plus, for each
  component, its points per event × expected count (or probability), using
  the current position-specific scoring rules.
- **Features:** use only information known before the deadline. Examples:
  rolling minutes, goals, assists, xG, xA, DefCon counts and bonus points;
  team and opponent strength; home/away. **No price** (see "Modelling decisions").
- **Split (agreed 2026-12-19):** by whole seasons, never shuffled.

  | Part | Train on | Check on | Used for |
  |---|---|---|---|
  | Validation, round 1 | 2016-17 to 2022-23 | 2023-24 | every choice: features, model type, settings |
  | Validation, round 2 | 2016-17 to 2023-24 | 2024-25 | the same; a change must help in both rounds |
  | Test | 2016-17 to 2024-25 | 2025-26 | opened once, at the end of Phase 2 |
  | Live check | 2016-17 to 2025-26 | 2026-27 so far, growing weekly | how the final model does this season |

  2025-26 is the test season because it is the latest full season and the
  first with DefCon, so its scoring rules match today's. Within a checked
  season, features may use its earlier gameweeks (that is what you know at
  the deadline), but the model is not retrained mid-season, which slightly
  understates real-use accuracy. DefCon has only 2025-26 onwards: it trains
  on 2025-26 GW1-25, validates on GW26-38, and is tested on 2026-27.
- **Metrics:** MAE per component and for total expected points, plus
  **Spearman rank correlation** within each (gameweek, position), averaged
  over gameweeks. FPL decisions are about ranking players, not exact
  points. The rank score counts only players who played at least once in
  the last 5 gameweeks, so easy-to-rank non-players don't flatter it.
  Predictions are made per match and summed per gameweek.
- **Baseline (last-5 average points), measured 2026-12-19** on
  single-match gameweeks: MAE 1.0-1.2 and rank score 0.38-0.44 in every
  season from 2020-21 to 2025-26 (about 0.40). That is the bar.
- **Benchmark: FPL's `ep_next` from our own snapshots, not the history
  `xP` (agreed 2026-12-19).** The vaastav `xP` (2020-21 to 2025-26; empty
  for 2026-27) scores a rank of 0.66-0.72, far above any pre-deadline
  forecast. Of the regular starters (60+ minutes in at least 4 of the last
  5) who then did not play, 28-46% had `xP` = 0 (81% in 2025-26). That
  suggests it was recorded after team news or after the match. It is kept
  as a labelled reference only. The real benchmark is `ep_next` from
  `player_snapshots`, saved before each deadline when "Update data" is
  pressed (from GW14 of 2026-27).
- **Model ladder:** the last-5 average baseline, then simple per-component
  models (Poisson or logistic regression), then HistGradientBoosting where
  it earns its place.
- **Known challenge:** points are zero-inflated and noisy, because many
  players score 1–2. Expect modest R². Beating the baseline on rank
  correlation is the real goal.

**Progress (2026-12-25):** Minutes model done (`minutes_model.py`):
boosting beats logistic regression and the baseline and is well
calibrated; last-gameweek features (`x_l1_*`) added. Goals model built
(`goals_model.py`): expected goals = P(plays) from the minutes model ×
E[goals | plays], Poisson loss. On both validation rounds, Poisson
regression and boosting tie (rank 0.20-0.22, FWD 0.27-0.33, MID 0.22-0.24,
deviance 0.18) and both beat the last-5 goals-per-match baseline (rank
0.13-0.16, deviance 0.31); total goals predicted are within 1-7% of the
actual totals. Dropping xG/xA changes nothing in the third decimal:
threat/creativity and recent goals already carry that signal. xG stays in
as decided. **Chosen: Poisson regression** (it ties with boosting and is
simpler and already familiar). `rank_score` in `evaluation.py` is the shared rank metric for
all components.
Assists model built (`assists_model.py`) on the same machinery, now shared
in `count_model.py` (saves can reuse it too). Poisson regression and
boosting tie again (rank 0.18-0.19 vs 0.17-0.19, deviance 0.18); the
baseline scores rank 0.10-0.11 and deviance 0.32-0.33. Both models predict
~7% too many goals and assists in 2024-25 (1-3% in 2023-24): worth a
look, e.g. at whether 2024-25 simply had fewer of both. **Chosen for
assists: Poisson regression.**
Clean-sheet / goals-conceded model built (`clean_sheet_model.py`): one
per team per fixture, predicting lambda = expected goals conceded with a
Poisson loss; P(clean sheet) = exp(-lambda), the "-1 per 2 conceded"
penalty is E[floor(goals/2)] from the same lambda, and per player
P(CS points) ~ P(60+) x P(team CS). New target `y_team_conceded` (the
whole match's goals against) added to `features`. **Chosen: Poisson
regression**, a clear win: deviance 1.12 vs 1.20-1.27, clean-sheet AUC
0.63-0.66 vs baseline 0.56-0.57, player rank (GK/DEF/MID) 0.24-0.28 vs
0.13-0.17; boosting is worse than the regression on this small team
table. Clean sheets predicted / actual: 1.00 in 2024-25, 1.15 in the
high-scoring 2023-24.
Saves (`saves_model.py`, goalkeepers only, on `count_model.py`): **Poisson
regression** (rank 0.50 vs baseline 0.36-0.44; better than boosting in
2023-24, level in 2024-25). Save points (1 per 3) use E[floor(saves/3)]
under the Poisson shape (`count_model.expected_floor_div`), and come out
right: predicted / actual 0.99 and 1.06.
DefCon (`defcon_model.py`, outfield only; own split
`evaluation.defcon_split`: 2025-26 GW1-25 vs GW26-38): P(plays) x P(hit |
plays). Both models beat the baseline on Brier (0.039 vs 0.044) and AUC
(0.90 vs 0.79) and edge it on rank (DEF + MID 0.31 vs 0.30; forwards are
left out of the rank, with hits in only 5 gameweeks). Logistic regression
and boosting tie; **chosen: logistic regression** (simpler, little data).
Both predict 10-16% too many hits, all of it in P(hit | plays): watch on
2026-27.
Bonus (`bonus_model.py`, on `count_model.py`): **Poisson regression**
(rank 0.21 vs boosting 0.19-0.20 and baseline 0.11-0.14; total within 1%).
DefCon actions are left out of its features: they exist only from
2025-26, so they are empty in both validation rounds.
**All seven components now have a chosen model.** Next: the Phase 2
summary, then the test season.

## Definition of done for the first usable version (end of phase 3)

Before each deadline, open the app and see:
1. Your squad.
2. Predicted points for every player.
3. A suggested captain.
4. The best transfer.

After the gameweek finishes, the app shows how its predictions compared
with the actual results.
