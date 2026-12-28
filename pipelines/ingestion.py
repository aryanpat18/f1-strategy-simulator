"""
FastF1 → PostgreSQL ingestion for one race weekend.

This module must stay free of Airflow imports. The Airflow DAG
(f1_ingestion_pipeline.py) and the command-line backfill
(backfill_seasons.py) both use it, and the backfill must also run on a machine
where Airflow is not installed.
"""

import os
import sys
from typing import Optional

import fastf1
import pandas as pd
from fastf1.core import Session as FF1Session
from fastf1.exceptions import DataNotLoadedError
from sqlalchemy.orm import Session as DBSession

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from db.calculate_metrics import calculate_pit_loss
from db.database import (
    SessionLocal,
    Race,
    Lap,
    QualifyingLap,
    SessionWeather,
    init_db,
)
from models.feature_config import get_circuit_key

CACHE_PATH = os.getenv("FASTF1_CACHE_PATH", "/opt/airflow/cache")


def enable_fastf1_cache() -> None:
    """Turn on the FastF1 disk cache. FastF1 raises if the folder is missing."""
    os.makedirs(CACHE_PATH, exist_ok=True)
    fastf1.Cache.enable_cache(CACHE_PATH)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _ingest_race_session(
    db: DBSession,
    race_id: int,
    ff1_session: FF1Session,
) -> None:
    """
    Parse race lap data from a pre-loaded FastF1 session and bulk-insert
    into the `laps` table.
    """
    laps_df = ff1_session.laps.copy()

    if laps_df.empty:
        raise ValueError("Race session returned zero laps — cannot continue.")

    laps_df = laps_df.dropna(
        subset=["LapTime", "Sector1Time", "Sector2Time", "Sector3Time", "Driver"]
    )
    laps_df["TyreLife"] = laps_df["TyreLife"].fillna(0).astype(int)
    laps_df["lap_seconds"] = laps_df["LapTime"].dt.total_seconds()

    laps_to_insert = [
        Lap(
            race_id=race_id,
            driver_code=row["Driver"],
            lap_number=int(row["LapNumber"]),
            lap_time_seconds=row["lap_seconds"],
            s1=row["Sector1Time"].total_seconds(),
            s2=row["Sector2Time"].total_seconds(),
            s3=row["Sector3Time"].total_seconds(),
            compound=row["Compound"],
            tyre_life=row["TyreLife"],
            is_pit_out_lap=pd.notnull(row["PitOutTime"]),
            team=row.get("Team"),
        )
        for _, row in laps_df.iterrows()
    ]

    db.bulk_save_objects(laps_to_insert)
    print(f"  ↳ Race: inserted {len(laps_to_insert)} lap rows.")


def _ingest_qualifying_session(
    db: DBSession,
    race_id: int,
    ff1_session: FF1Session,
    session_type: str,
) -> None:
    """
    Parse qualifying lap data and bulk-insert into `qualifying_laps`.
    """
    laps_df = ff1_session.laps.copy()

    if laps_df.empty:
        print(f"  ↳ {session_type}: no laps found — skipping.")
        return

    laps_df = laps_df.dropna(subset=["Driver"])
    laps_df["TyreLife"] = laps_df["TyreLife"].fillna(0).astype(int)

    def _safe_seconds(td) -> Optional[float]:
        try:
            return td.total_seconds() if pd.notnull(td) else None
        except Exception:
            return None

    def _is_deleted(row) -> bool:
        val = row.get("Deleted", False)
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() == "true"
        return bool(val) if pd.notnull(val) else False

    rows_to_insert = [
        QualifyingLap(
            race_id=race_id,
            session_type=session_type,
            driver_code=row["Driver"],
            lap_number=int(row["LapNumber"]),
            lap_time_seconds=_safe_seconds(row.get("LapTime")),
            s1=_safe_seconds(row.get("Sector1Time")),
            s2=_safe_seconds(row.get("Sector2Time")),
            s3=_safe_seconds(row.get("Sector3Time")),
            compound=row.get("Compound"),
            tyre_life=row["TyreLife"],
            is_deleted=_is_deleted(row),
            team=row.get("Team"),
        )
        for _, row in laps_df.iterrows()
    ]

    db.bulk_save_objects(rows_to_insert)
    print(f"  ↳ {session_type}: inserted {len(rows_to_insert)} qualifying lap rows.")


def _ingest_weather(
    db: DBSession,
    race_id: int,
    ff1_session: FF1Session,
    session_type: str,
) -> None:
    """
    Persist the full FastF1 weather time-series into `session_weather`.
    """
    weather_df = ff1_session.weather_data

    if weather_df is None or weather_df.empty:
        print(f"  ↳ {session_type}: no weather data available — skipping.")
        return

    weather_rows = []
    for _, row in weather_df.iterrows():
        try:
            time_offset = row["Time"].total_seconds()
        except Exception:
            continue

        weather_rows.append(
            SessionWeather(
                race_id=race_id,
                session_type=session_type,
                time_offset_seconds=time_offset,
                air_temp=_safe_float(row.get("AirTemp")),
                track_temp=_safe_float(row.get("TrackTemp")),
                humidity=_safe_float(row.get("Humidity")),
                pressure=_safe_float(row.get("Pressure")),
                wind_speed=_safe_float(row.get("WindSpeed")),
                wind_direction=_safe_float(row.get("WindDirection")),
                rainfall=bool(row.get("Rainfall", False)),
            )
        )

    db.bulk_save_objects(weather_rows)
    print(f"  ↳ {session_type} weather: inserted {len(weather_rows)} observations.")


def _safe_float(val) -> Optional[float]:
    """Convert a value to float, returning None if not convertible."""
    try:
        return float(val) if pd.notnull(val) else None
    except (TypeError, ValueError):
        return None


def _load_session(
    year: int,
    round_num: int,
    session_type: str,
) -> Optional[FF1Session]:
    """
    Attempt to load a FastF1 session.
    Returns None for non-existent session types (e.g. SQ on non-sprint weekends).
    """
    try:
        session = fastf1.get_session(year, round_num, session_type)
        session.load(laps=True, telemetry=False, weather=True, messages=False)
        return session
    except ValueError as e:
        print(f"  ↳ {session_type}: session does not exist for {year} R{round_num} — skipping. ({e})")
        return None
    except Exception:
        raise


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def validate_and_ingest_f1_data(**kwargs) -> None:
    """
    Ingest all sessions for a given (year, round).

    Called by the Airflow DAG and by backfill_seasons.py. Both pass
    params={"year": ..., "round": ...}.

    Idempotency: if a Race row already exists for (year, round), it is
    deleted first. All child rows are removed via CASCADE.
    """
    year = kwargs["params"]["year"]
    round_num = kwargs["params"]["round"]

    print(f"🚀 Starting ingestion for {year} Round {round_num}")
    init_db()
    enable_fastf1_cache()

    print(f"📡 Loading Race session...")
    race_session = fastf1.get_session(year, round_num, "R")
    race_session.load(laps=True, telemetry=False, weather=True, messages=False)
    try:
        total_laps = int(race_session.total_laps or 0)
    except DataNotLoadedError as e:
        raise RuntimeError(
            f"No timing data for {year} Round {round_num}. Since October 2026 Formula 1 "
            "requires an F1TV account for it: set F1_USERNAME and F1_PASSWORD. "
            "Requests from cloud servers may be refused even with an account."
        ) from e

    print(f"📡 Loading Qualifying session...")
    quali_session = _load_session(year, round_num, "Q")

    print(f"📡 Checking for Sprint Qualifying session...")
    sprint_quali_session = _load_session(year, round_num, "SQ")

    db = SessionLocal()
    try:
        existing_race = (
            db.query(Race).filter(Race.year == year, Race.round == round_num).first()
        )
        if existing_race:
            print(f"🧹 Cleaning existing data for Race ID: {existing_race.id}")
            db.delete(existing_race)
            db.commit()

        circuit_key = get_circuit_key(race_session.event.get("Location", "unknown"))

        new_race = Race(
            year=year,
            round=round_num,
            event_name=race_session.event["EventName"],
            total_laps=total_laps,
            circuit_key=circuit_key,
        )
        db.add(new_race)
        db.commit()
        db.refresh(new_race)
        race_id = new_race.id
        print(f"✅ Race row created — ID: {race_id}, Event: {new_race.event_name}")

        print(f"💾 Persisting Race ('R') data...")
        _ingest_race_session(db, race_id, race_session)
        _ingest_weather(db, race_id, race_session, "R")
        db.commit()

        if quali_session is not None:
            print(f"💾 Persisting Qualifying ('Q') data...")
            _ingest_qualifying_session(db, race_id, quali_session, "Q")
            _ingest_weather(db, race_id, quali_session, "Q")
            db.commit()
        else:
            print("⚠️  Qualifying session unavailable — skipping Q data.")

        if sprint_quali_session is not None:
            print(f"💾 Persisting Sprint Qualifying ('SQ') data...")
            _ingest_qualifying_session(db, race_id, sprint_quali_session, "SQ")
            _ingest_weather(db, race_id, sprint_quali_session, "SQ")
            db.commit()

        calculate_pit_loss()
        print("✅ Ingestion complete.")

    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
