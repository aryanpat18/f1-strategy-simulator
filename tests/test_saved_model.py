"""The trained model in models/artifacts, and the track names it was trained on."""

import pandas as pd
import pytest

from models.feature_config import CATEGORICAL_FEATURES, get_circuit_key
from models.lap_time_model import LapTimeModel


@pytest.fixture(scope="module")
def model():
    m = LapTimeModel("models/artifacts")
    assert m._artifacts_exist()
    m._load_models()
    return m


def predict(model, **columns):
    lap = {
        "driver_id": "VER", "circuit_key": "bahrain", "tire_compound": "MEDIUM",
        "lap_number": 20, "race_progress": 0.35, "fuel_load": 37.0, "stint_number": 1,
    }
    return model.predict_quantiles_batch(pd.DataFrame({**lap, **columns}))


@pytest.mark.parametrize("compound", ["SOFT", "MEDIUM", "HARD"])
def test_older_tyres_are_never_faster(model, compound):
    p10, p50, p90 = predict(model, tire_compound=compound, tire_age=range(30))

    assert (p50[1:] >= p50[:-1]).all()
    assert p50[-1] > p50[0]
    assert (p10 < p50).all() and (p50 < p90).all()


def test_more_fuel_is_never_faster(model):
    _, p50, _ = predict(model, tire_age=10, fuel_load=[float(x) for x in range(57)])

    assert (p50[1:] >= p50[:-1]).all()


def test_batch_predictions_match_single_laps(model):
    laps = [
        {"driver_id": driver, "circuit_key": "bahrain", "tire_compound": compound,
         "tire_age": age, "lap_number": age + 5, "fuel_load": 50.0 - age, "stint_number": 2}
        for driver, compound, age in [
            ("VER", "SOFT", 3), ("HAM", "HARD", 30), ("unknown", "MEDIUM", 0),
            ("LEC", "INTERMEDIATE", 12),
        ]
    ]
    batch = model.predict_quantiles_batch(pd.DataFrame(laps))

    for i, lap in enumerate(laps):
        assert [quantile[i] for quantile in batch] == pytest.approx(model.predict_quantiles(lap))


@pytest.mark.parametrize(
    "location, key",
    [
        ("Sakhir", "bahrain"),
        ("Spa-Francorchamps", "belgian"),
        ("Monte Carlo", "monaco"),
        ("Monaco", "monaco"),
        ("Miami Gardens", "miami"),
        ("São Paulo", "são_paulo"),
        ("Barcelona", "spanish"),
    ],
)
def test_ingested_track_names_match_the_trained_model(model, location, key):
    column = CATEGORICAL_FEATURES.index("circuit_key")
    trained_keys = model.models["p50"].booster_.pandas_categorical[column]

    assert get_circuit_key(location) == key
    assert key in trained_keys


def test_madrid_is_not_treated_as_barcelona():
    # The 2026 "Spanish Grand Prix" is in Madrid.
    assert get_circuit_key("Madrid") == "madrid"
