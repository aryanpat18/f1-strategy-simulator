# F1 Strategy Intelligence Platform — Developer Guide

## Architecture Overview

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│  Streamlit   │────▶│  FastAPI      │────▶│  PostgreSQL     │
│  Dashboard   │     │  API Server   │     │  (f1_strategy_db)│
│  :8501       │     │  :8000        │     │  :5432          │
└─────────────┘     └──────┬───────┘     └─────────────────┘
                           │                      ▲
                    ┌──────▼───────┐               │
                    │  ML Models    │               │
                    │  (LightGBM)   │               │
                    │  + Simulation  │               │
                    │  + Optimizer   │               │
                    └──────────────┘               │
                                                   │
                    ┌──────────────┐               │
                    │  Airflow      │───────────────┘
                    │  (ingestion)  │
                    │  :8080        │
                    └──────────────┘
```

## Where it runs

| Service | Local (Docker) | Hosted |
|---------|---------------|--------|
| Dashboard | http://localhost:8501 | None. The old Streamlit Cloud link no longer opens. |
| API | http://localhost:8000/docs | https://f1-strategy-api-896p.onrender.com/docs (free plan, slow first request) |
| Airflow | http://localhost:8080 | Local only |
| Postgres | localhost:5432 (f1_user / f1_password / f1_strategy_db) | Set by `DATABASE_URL` in Render |

## Quick start

```bash
docker compose up --build
```

The API loads the trained model from `models/artifacts/`, so predictions work without training. A new database has no races in it.

## Loading race data

Since October 2026 Formula 1 has required an F1TV account for the data FastF1 reads. Set `F1_USERNAME` and `F1_PASSWORD` in the shell that starts Docker. FastF1 reads them itself.

```bash
# One season, without retraining the model
docker compose exec airflow python /app/pipelines/backfill_seasons.py --years 2024 --no-train
```

- Rounds already in the database are skipped unless you pass `--force`.
- Without `--no-train` the script retrains the model and overwrites `models/artifacts/`.
- Formula 1 refuses requests from GitHub's servers, even with an account. This is why there is no scheduled GitHub Actions job.
- Keep Airflow imports out of `pipelines/ingestion.py` and `pipelines/backfill_seasons.py`. The backfill has to run where Airflow is not installed.

## Tests

```bash
pip install -r requirements-test.txt   # Python 3.10 or later
pytest
```

They need no database and no network.

---

## Status (December 28, 2026)

Checked on this date:

- The hosted API answers and holds 131 races, from 2020 to the last round of 2025. It has no 2026 races, and its `team` columns are empty.
- Locally, Docker Compose starts all four services. Airflow ingested the 2024 Bahrain race from a saved FastF1 cache, trained a model and simulated five drivers. All five dashboard views opened with that data.

Not checked: ingestion with a signed-in F1TV account.

---

## ML Feature Contract

**CRITICAL**: The feature contract is defined ONCE in `models/feature_config.py`.
All consumers import from there. Never define feature lists locally.

```
models/feature_config.py  ←── SINGLE SOURCE OF TRUTH
    ├── models/lap_time_model.py      (imports FEATURE_COLUMNS, CATEGORICAL_FEATURES, etc.)
    ├── models/train_lap_time_model.py (imports FEATURE_COLUMNS, get_regulation_era)
    └── models/simulation_engine.py    (imports get_regulation_era)
```

### 12 Features
| Feature | Type | Source |
|---------|------|--------|
| driver_id | categorical | driver_code from laps |
| team_id | categorical | team from laps (was empty when the saved model was trained, so it has no effect yet) |
| circuit_key | categorical | circuit_key from races |
| lap_number | numeric | lap_number from laps |
| race_progress | numeric | lap_number / total_laps (0-1) |
| tire_compound | categorical | compound from laps |
| tire_age | numeric | tyre_life from laps |
| fuel_load | numeric | total_laps - lap_number (proxy) |
| track_temp | numeric | from session_weather |
| air_temp | numeric | from session_weather |
| regulation_era | categorical | derived from year (v8_era/v6_hybrid/ground_effect/2026_pu) |
| stint_number | numeric | inferred from tyre_life resets |

### Model Architecture
- One LightGBM model for the expected lap (`p50`), saved as `lap_time_model_p50.joblib`
- Monotone constraints: a lap can never get faster with more `tire_age` or `fuel_load`. LightGBM does not allow these with a quantile objective, so `p50` uses the L2 objective.
- `p10` and `p90` are `p50` plus fixed offsets per compound, taken from validation errors and saved in `residual_offsets.joblib`
- Training data: dry race laps from 2022 onwards, after the filters listed in `train_lap_time_model.py`
- Fallback: a flat 90.0s lap if the saved files are missing

### Model Quality (last training, April 26, 2026)
- `p50` mean absolute error: 0.413s
- 10.0% of laps fall below `p10` and 90.0% below `p90`. The offsets were set on these same validation laps, so this is not an independent check.
- The validation laps are a random 20%, so they come from races the model also trained on. Expect a larger error on a new race.

### Key Performance Rule
**NEVER call `predict_quantiles()` in loops.** Use `predict_quantiles_batch()` instead.
Batch = 1 LightGBM forward pass for N rows. Loop = N forward passes. ~800x speedup.
To compare many plans for one race, build one `LapTable` and pass it to every simulation.

---

## Database Schema

```sql
-- Core tables
races (id, year, round, event_name, total_laps, circuit_key)
laps (id, race_id FK, driver_code, lap_number, lap_time_seconds, s1, s2, s3, compound, tyre_life, is_pit_out_lap, team)
qualifying_laps (id, race_id FK, session_type, driver_code, lap_number, lap_time_seconds, s1, s2, s3, compound, tyre_life, is_deleted, team)
session_weather (id, race_id FK, session_type, time_offset_seconds, air_temp, track_temp, humidity, pressure, wind_speed, wind_direction, rainfall)

-- Derived/computed tables
track_metrics (id, event_name UNIQUE, avg_pit_loss, fuel_penalty_per_lap)
track_models (id, race_id FK, compound, deg_coefficient, base_pace, mae_error, r2_score)
simulation_results (id, race_id FK, driver_code, strategy_compounds, strategy_stints, mean_time, std_time, p10, p50, p90)
model_residuals (id, race_id, driver_id, lap_number, predicted_time, actual_time, error)
```

All child tables use `ON DELETE CASCADE` from `races.id`.

### `races.circuit_key`
The saved model knows tracks by keys taken from event names, such as `bahrain`. FastF1 reports locations, such as `Sakhir`. `get_circuit_key()` in `models/feature_config.py` converts one to the other. Add new tracks there before retraining.

---

## File Map

### Models Layer
```
models/
├── feature_config.py          # Feature contract (SINGLE SOURCE OF TRUTH) — 12 features
├── lap_time_model.py          # LightGBM lap-time model (p50, with p10/p90 offsets)
├── train_lap_time_model.py    # Training pipeline (SQL → features → train → save)
├── lap_table.py               # Every lap a race could contain, predicted in one model call
├── simulation_engine.py       # Monte Carlo race simulation + degradation + safety car
├── modeling_engine.py         # Orchestrator (train + simulate + optimize + DB lookups)
├── model_config.py            # SimulationConfig, ModelConfig dataclasses
├── strategy_generator.py      # Generates valid race strategies (compound-specific limits)
├── tire_rules.py              # FIA tire rules validation
├── optimization/
│   ├── strategy_optimizer.py  # Scores every legal plan, then simulates the best ones
│   └── optimizer_config.py    # OptimizerConfig dataclass
└── post_race/
    ├── counterfactual.py      # Replays a finished race with different strategies
    ├── residual_logger.py     # Prediction error logging to DB
    └── residual_analysis.py   # Post-race analysis utilities
```

### API Layer
```
api/
├── main.py                    # FastAPI app, mounts routers, init_db on startup
├── deps.py                    # Dependency injection (cached ModelingEngine singleton)
├── schemas.py                 # Pydantic request/response models (all include circuit_key/team_id)
└── routes/
    ├── simulation.py          # POST: /simulate/auto, /manual, /optimize, /degradation, /safety-car
    ├── post_race.py           # POST: /post-race/counterfactual
    └── data.py                # GET: /races, /drivers, /teams, /tracks, /race-analysis, /pre-race
```

### Dashboard Layer
```
streamlit_app.py               # Streamlit dashboard with five views

dashboard/
└── api_client.py              # HTTP client wrapping all API endpoints
```

### Data Layer
```
db/
├── database.py                # SQLAlchemy ORM models + engine + init_db()
├── init.sql                   # Schema DDL + migration ALTER TABLEs (safe to re-run)
└── calculate_metrics.py       # Pit loss calculation per track

pipelines/
├── ingestion.py               # FastF1 → PostgreSQL for one race weekend (no Airflow imports)
├── f1_ingestion_pipeline.py   # Airflow DAG: ingest + train + auto-simulate
├── f1_season_master.py        # Airflow DAG: iterate all rounds in a season
└── backfill_seasons.py        # CLI bulk ingestion (--years, --force, --dry-run, --no-train)
```

### Docker / Build
```
docker-compose.yaml            # 4 services: db, api, dashboard, airflow
Dockerfile.api                 # Python 3.9 + FastAPI + LightGBM (self-contained pip install)
Dockerfile.dashboard           # Python 3.9 + Streamlit
Dockerfile.airflow             # Airflow 2.7.1 on Python 3.11 + ingestion and training packages
requirements.txt               # Dashboard-only deps (used by Streamlit Cloud)
requirements-pipeline.txt      # Ingestion and training deps (used by Dockerfile.airflow)
requirements-test.txt          # Pipeline deps + pytest
requirements-full.txt          # Old combined list, not used by anything
requirements-dashboard.txt     # Same as requirements.txt (kept for clarity)
```

---

## API Endpoints

### Data (GET)
| Endpoint | Description | Status |
|----------|-------------|--------|
| `/data/races?year=2024` | List ingested races | Works |
| `/data/drivers?year=2024` | List driver codes | Works |
| `/data/teams?year=2024` | List team names | Works (empty on the hosted API, where the team column is empty) |
| `/data/tracks` | Pit loss constants per track | Works |
| `/data/race/{year}/{round}` | Race detail + pre-computed simulations | Works |
| `/data/race-analysis/{year}/{round}` | Full lap data + stint breakdown per driver | Works |
| `/data/pre-race/{year}/{event_name}` | Season form (normalized) + track history | Works |

### Simulation (POST)
| Endpoint | Description | Status |
|----------|-------------|--------|
| `/simulate/auto` | Run Monte Carlo for a driver/race | Works (real preds with trained model) |
| `/simulate/optimize` | Scores every legal plan, then simulates the best 100 | Works |
| `/simulate/degradation` | Lap-by-lap p10/p50/p90 degradation curve | Works |
| `/simulate/safety-car` | Pit vs stay out under safety car | Works |
| `/simulate/manual` | Time for one hand-made strategy at a fixed lap time | Works |
| `/post-race/counterfactual` | Replay a finished race with different strategies | Works |

All simulation endpoints accept optional `circuit_key` and `team_id` fields.
If omitted, they are auto-looked up from the database.

---

## Airflow Pipelines

### `f1_strategy_production_pipeline` (manual trigger)
Params: `year`, `round`
1. **ingest_and_clean_race_data**: Fetches R + Q + SQ sessions from FastF1, persists laps/weather/team/circuit_key
2. **run_modeling_and_simulation**: Trains LightGBM, auto-simulates top 5 drivers

### `f1_season_master` (weekly)
Iterates all rounds in a season, triggers production pipeline for each.

### Idempotency
Every `(year, round)` ingestion deletes the existing Race row first.
`ON DELETE CASCADE` clears all child tables atomically.

---

## Environment Variables
| Variable | Default | Used By |
|----------|---------|---------|
| `DATABASE_URL` | `postgresql://f1_user:f1_password@db:5432/f1_strategy_db` | API, Airflow |
| `API_URL` | `http://api:8000` (Docker) or via `st.secrets` (Cloud) | Dashboard |
| `F1_USERNAME`, `F1_PASSWORD` | none | FastF1, for the F1TV sign-in |
| `MODEL_DIR` | `/app/models/artifacts` | API, Airflow |
| `FASTF1_CACHE_PATH` | `/opt/airflow/cache` | Airflow |
| `MIN_TRAINING_YEAR` | `2022` | Training pipeline |
| `PIT_LOSS_SECONDS` | `22.0` | Simulation |
| `LAP_VARIANCE` | `0.1` | Simulation |

---

## Strategy Generator Rules
- Compounds required: Must use at least 2 different dry compounds per race
- Compound max stint limits: SOFT ≤ 20, MEDIUM ≤ 30, HARD ≤ 45, INTER ≤ 30, WET ≤ 25
- Min stint: 5 laps
- Max stops: configurable (default 2)
- Wet races: only INTERMEDIATE and WET compounds

### `/simulate/optimize`
- Predicts every possible lap of the race once (`LapTable`), scores every legal plan, then simulates the best 100 (`max_strategies`). The best plan of each tyre order is always included.
- Score: mean race time + `risk_penalty` x standard deviation. Both are exact sums, because simulated laps are independent. If laps ever stop being independent, this shortcut no longer holds.
- All plans in one run share a random seed, so luck does not decide between close plans.
- In the response, `strategies_evaluated` counts the plans scored and `trials` the plans simulated.

### `/simulate/auto`
- Simulates a pool of 60 plans. Every compound order that can cover the distance gets an equal share, with stint lengths spread evenly.
- Keep the pool above the number of valid orders (21 to 30 for 44 to 78 laps with two stops), or some orders are left out.

## Safety Car Rules
- The safety car covers 3 laps, starting with the lap it is deployed on. Both options drive them at the same fixed time: 1.6 times the median predicted lap (`SC_PACE_FACTOR`).
- A stop during those laps costs 12s, in either option. Any other stop costs the normal pit loss.
- The new tyre is HARD for more than 20 remaining laps, otherwise MEDIUM. If that would break the two-compound rule, another compound is chosen.

---

## Known Issues

| Issue | Where |
|-------|-------|
| `/simulate/auto` tries only a few stint splits per tyre order. In tests on six tracks its pick was up to 2.3s off the best possible plan (Spain, 66 laps). `/simulate/optimize` has no such gap. | `strategy_generator.py` |
| The "pit" option in the safety-car comparison makes one stop and runs to the end, even past the tyre's stint limit. HARD-MEDIUM with a safety car on lap 20 of 57 gives 37 laps on MEDIUM (limit 30). | `simulation_engine.py` |
| That stop always fits dry tyres, even in a wet race. | `simulation_engine.py` |
| Tyres age at the normal rate behind the safety car. | `simulation_engine.py` |
| The model has seen no 2026 races and no team names. | `models/artifacts/` |
| Drivers are simulated independently, with no traffic or overtaking. | `post_race/counterfactual.py` |
| `great-expectations` in `requirements-full.txt` is unused. | `requirements-full.txt` |

---

## Future Improvements (Not Started)

1. **Real-time race tracking** — WebSocket feed from FastF1 live timing
2. **Driver-specific tire degradation models** — separate deg curves per driver
3. **Weather forecast integration** — predict rain probability for strategy
4. **Gap analysis** — simulate undercut/overcut vs specific rivals
5. **Historical strategy accuracy** — compare pre-race predictions vs actual race outcomes
6. **Multi-driver optimization** — optimize team strategy for both cars simultaneously
7. **2026 regulation era** — new PU rules will change car performance characteristics
