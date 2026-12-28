# F1 Strategy Simulator

This project predicts Formula 1 lap times and uses them to compare pit-stop strategies. It loads past races into a database, trains a model on them, simulates each strategy many times, and shows the results in a dashboard.

![Dashboard showing a recommended strategy for the 2024 Bahrain Grand Prix](docs/dashboard.jpg)

You can use it to:

- find the fastest pit-stop plan for a driver and race
- compare pitting under a safety car with staying out
- look at past races lap by lap
- replay a finished race with a different strategy for one or two drivers

## How it works

| Part | What it does | Code |
|---|---|---|
| Ingestion | Reads laps, tyres and weather with [FastF1](https://github.com/theOehrly/Fast-F1). Runs from Airflow or the command line. | `pipelines/` |
| Database | Stores races, laps, qualifying, weather and results in PostgreSQL. | `db/` |
| Lap-time model | LightGBM model that predicts a lap from 12 inputs, such as driver, track, tyre, tyre age and fuel. | `models/lap_time_model.py` |
| Simulation | Monte Carlo: adds up randomly drawn lap times and pit-stop time for a whole race. | `models/simulation_engine.py` |
| Strategy search | Optuna picks which strategies to simulate and ranks them by time and consistency. | `models/optimization/` |
| API | FastAPI service used by the dashboard. | `api/` |
| Dashboard | Streamlit app with five views. | `streamlit_app.py` |

Older tyres and heavier fuel must never make a predicted lap faster. Without that rule, cars getting lighter during a race hid the tyre wear. The trained model is included in `models/artifacts/`. Its average error was 0.41 seconds a lap on held-out laps from 2022 to 2025 races.

## Run it

You need Docker.

```bash
docker compose up --build
```

- Dashboard: http://localhost:8501
- API docs: http://localhost:8000/docs
- Airflow: http://localhost:8080 (user `admin`; to see the password, run `docker compose exec airflow cat /opt/airflow/standalone_admin_password.txt`)

A new database is empty. The simulation endpoints work straight away with the included model, but the dashboard needs race data. To load a season:

```bash
docker compose exec airflow python /app/pipelines/backfill_seasons.py --years 2024 --no-train
```

Since October 2026, Formula 1 has required a paid F1TV account for this data. Set `F1_USERNAME` and `F1_PASSWORD` in your shell before starting Docker.

A hosted copy of the API is at https://f1-strategy-api-896p.onrender.com/docs. It has the 2020 to 2025 seasons. It sleeps when idle, so the first request can take a minute. There is no hosted dashboard.

## Tests

The tests cover the tyre rules, the strategy pool, the simulation and safety-car arithmetic, the included model and two past startup failures. They need Python 3.10 or later, but no database or network.

```bash
pip install -r requirements-test.txt
pytest
```

## Built with Claude Code

Aryan Patel built this project with Claude Code, Anthropic's coding agent. Most commits carry a `Co-Authored-By: Claude` line. [`CLAUDE.md`](CLAUDE.md) is the guide that gives Claude Code the project's structure and rules, and `f1_claude_code_handoff.docx` is an earlier brief. Aryan merged the April 2026 work through pull requests 1 and 2.

## Known limits

- **New races need a sign-in.** Loading was last tested with a saved copy of one 2024 race, not with a signed-in F1TV account.
- **No automatic updates.** A weekly GitHub Actions job was removed because [Formula 1 blocks requests from GitHub's servers](https://github.com/theOehrly/Fast-F1/issues/988). It had never completed a run.
- **The accuracy figure is optimistic.** Test laps were picked at random, so the model had already seen other laps from the same races.
- **No 2026 cars.** The model was trained on 2022 to 2025 races, before the 2026 rule changes. It also had no team names to learn from.
- **The search can miss the best plan.** It includes every possible tyre order with one or two stops, but only a few stint lengths for each, and one run simulates about 40 of its 100 candidates. By the model's own predictions, it found the best plan every time at 44, 57 and 70 laps (12 test runs each). At 78 laps its picks were 3.6 seconds slower than the best plan on average, and 9.5 at worst.
- **The safety-car view is simple.** It assumes three slow laps. Pitting means one stop and then the same tyres to the end, even if they would not normally last that long.
- **Drivers are simulated alone.** Traffic and overtaking are not modelled, and the spread of race times is narrower than in real races.
