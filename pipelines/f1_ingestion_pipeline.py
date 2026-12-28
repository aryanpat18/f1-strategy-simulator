"""
F1 Strategy Production Pipeline — Airflow DAG

Tasks:
  1. validate_and_ingest_f1_data  — Fetches R + Q (+ SQ for sprint weekends),
                                    persists laps, qualifying laps, and weather.
  2. run_automation_suite         — Trains LapTimeModel, then runs strategy
                                    optimization for the ingested race and
                                    persists results to simulation_results.

Idempotency guarantee:
  Every (year, round) ingestion deletes the existing Race row first. Because all
  child tables (laps, qualifying_laps, session_weather, track_models,
  simulation_results) are declared with ON DELETE CASCADE, a single
  db.delete(race) + db.commit() clears everything atomically.
"""

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.models.param import Param
from datetime import datetime, timedelta
import sys
import os

from sqlalchemy import create_engine

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from db.database import SessionLocal, Race, SimulationResult
from pipelines.ingestion import validate_and_ingest_f1_data

from models.modeling_engine import ModelingEngine
from models.model_config import SimulationConfig, ModelConfig
from models.optimization.optimizer_config import OptimizerConfig


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_DIR = os.getenv("MODEL_DIR", "/opt/airflow/models/artifacts")

# Drivers to auto-simulate after each ingestion.
# Covers the current grid's top performers across teams.
AUTO_SIMULATE_DRIVERS = ["VER", "NOR", "LEC", "HAM", "RUS"]
AUTO_SIMULATE_NUM_SIMULATIONS = 200


# ---------------------------------------------------------------------------
# Airflow task: train + auto-simulate
# ---------------------------------------------------------------------------


def run_automation_suite(**kwargs) -> None:
    """
    Airflow task — after ingestion:
      1. Train and save the LapTimeModel on all available data.
      2. Run strategy simulation for AUTO_SIMULATE_DRIVERS against the
         just-ingested race and persist results to simulation_results.

    Step 2 populates the DB with pre-computed strategy rankings so the
    dashboard can load them instantly without waiting for a simulation.
    """
    year = kwargs["params"]["year"]
    round_num = kwargs["params"]["round"]
    print(f"🧠 Running automation suite for {year} Round {round_num}")

    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL environment variable is not set.")

    db_engine = create_engine(database_url)

    modeling_engine = ModelingEngine(
        model_config=ModelConfig(model_dir=MODEL_DIR),
        simulation_config=SimulationConfig(
            pit_loss_seconds=float(os.getenv("PIT_LOSS_SECONDS", 22.0)),
            lap_variance=float(os.getenv("LAP_VARIANCE", 0.1)),
            default_fuel_load=float(os.getenv("DEFAULT_FUEL_LOAD", 100.0)),
        ),
        optimizer_config=OptimizerConfig(
            num_simulations=int(os.getenv("OPT_NUM_SIMULATIONS", 300)),
            risk_penalty=float(os.getenv("OPT_RISK_PENALTY", 1.0)),
            n_trials=int(os.getenv("OPT_N_TRIALS", 60)),
            max_strategies=int(os.getenv("OPT_MAX_STRATEGIES", 100)),
            max_stops=int(os.getenv("OPT_MAX_STOPS", 2)),
        ),
        db_engine=db_engine,
    )

    # ------------------------------------------------------------------
    # Step 1: Train model
    # ------------------------------------------------------------------
    print("🛠️  Training LapTimeModel...")
    modeling_engine.train_and_save_all_models()
    print("✅ Training complete.")

    # ------------------------------------------------------------------
    # Step 2: Auto-simulate top drivers for this race
    # ------------------------------------------------------------------
    db = SessionLocal()
    try:
        race = (
            db.query(Race)
            .filter(Race.year == year, Race.round == round_num)
            .first()
        )
        if race is None:
            print(f"⚠️  Race {year} R{round_num} not found in DB — skipping simulation.")
            return

        race_id = race.id
        race_laps = race.total_laps or 52  # fallback if total_laps not set
        event_name = race.event_name

        # Delete existing simulation results for this race
        db.query(SimulationResult).filter(
            SimulationResult.race_id == race_id
        ).delete()
        db.commit()

        print(f"🏎️  Auto-simulating {len(AUTO_SIMULATE_DRIVERS)} drivers for {event_name} ({race_laps} laps)...")

        for driver_id in AUTO_SIMULATE_DRIVERS:
            try:
                result = modeling_engine.simulate_driver_gp(
                    year=year,
                    round_number=round_num,
                    driver_id=driver_id,
                    race_laps=race_laps,
                    num_simulations=AUTO_SIMULATE_NUM_SIMULATIONS,
                    is_wet_race=False,
                    circuit_key=race.circuit_key or "unknown",
                )

                # Persist top 5 strategies per driver
                rows = []
                for r in result["results"][:5]:
                    rows.append(
                        SimulationResult(
                            race_id=race_id,
                            driver_code=driver_id,
                            strategy_compounds="-".join(r["strategy"]["compounds"]),
                            strategy_stints="-".join(str(s) for s in r["strategy"]["stints"]),
                            mean_time=r["mean_time"],
                            std_time=r["std_time"],
                            p10=r["p10"],
                            p50=r["p50"],
                            p90=r["p90"],
                        )
                    )
                db.bulk_save_objects(rows)
                db.commit()
                print(f"  ↳ {driver_id}: best strategy {result['results'][0]['strategy']['compounds']} — {result['results'][0]['p50']:.1f}s median")

            except Exception as e:
                print(f"  ↳ {driver_id}: simulation failed — {e}")
                continue

        print("✅ Auto-simulation complete.")

    except Exception as e:
        db.rollback()
        print(f"❌ Auto-simulation error: {e}")
        # Don't re-raise — training succeeded, simulation failure is non-critical
    finally:
        db.close()


# ---------------------------------------------------------------------------
# DAG definition
# ---------------------------------------------------------------------------

default_args = {
    "owner": "aryan",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    "f1_strategy_production_pipeline",
    default_args=default_args,
    start_date=datetime(2024, 1, 1),
    schedule_interval=None,
    catchup=False,
    params={
        "year": Param(2024, type="integer"),
        "round": Param(1, type="integer"),
    },
) as dag:

    ingest_task = PythonOperator(
        task_id="ingest_and_clean_race_data",
        python_callable=validate_and_ingest_f1_data,
    )

    automate_task = PythonOperator(
        task_id="run_modeling_and_simulation",
        python_callable=run_automation_suite,
    )

    ingest_task >> automate_task