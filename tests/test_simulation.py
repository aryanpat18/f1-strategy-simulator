"""Monte Carlo simulation, checked with a lap-time model whose answers are known."""

import numpy as np
import pytest

from models.optimization.strategy_optimizer import StrategyOptimizer
from models.post_race.counterfactual import DriverContext, Strategy, simulate_driver_cumtime
from models.simulation_engine import SimulationEngine

BASE = 90.0
WEAR_PER_LAP = 0.1
PIT_LOSS = 22.0


class KnownModel:
    """Every lap takes 90 s plus 0.1 s per lap of tyre age, almost without noise."""

    def predict_quantiles_batch(self, df):
        p50 = BASE + WEAR_PER_LAP * df["tire_age"].to_numpy(dtype=float)
        return p50 - 1e-6, p50, p50 + 1e-6


def expected_time(stints):
    driving = sum(BASE * n + WEAR_PER_LAP * n * (n - 1) / 2 for n in stints)
    return driving + PIT_LOSS * (len(stints) - 1)


@pytest.fixture
def engine():
    return SimulationEngine(KnownModel(), pit_loss_seconds=PIT_LOSS)


@pytest.mark.parametrize(
    "stints, compounds",
    [([27, 30], ["MEDIUM", "HARD"]), ([15, 21, 21], ["SOFT", "HARD", "MEDIUM"])],
)
def test_race_time_is_driving_plus_one_pit_loss_per_stop(engine, stints, compounds):
    times = engine._simulate_strategy_monte_carlo(
        {"stints": stints, "compounds": compounds}, num_simulations=50
    )

    assert times.shape == (50,)
    assert times == pytest.approx(expected_time(stints), abs=0.01)


def test_single_compound_dry_strategy_is_refused(engine):
    with pytest.raises(ValueError):
        engine._simulate_strategy_monte_carlo(
            {"stints": [27, 30], "compounds": ["HARD", "HARD"]}, num_simulations=10
        )


def test_degradation_curve_restarts_after_the_stop(engine):
    curve = engine.predict_degradation_curve(
        {"stints": [20, 37], "compounds": ["MEDIUM", "HARD"]}
    )

    assert curve["laps"] == list(range(1, 58))
    assert curve["pit_laps"] == [20]
    assert curve["compound"][19:21] == ["MEDIUM", "HARD"]
    assert curve["p50"][19] == pytest.approx(BASE + 19 * WEAR_PER_LAP)
    assert curve["p50"][20] == pytest.approx(BASE)


def test_optimizer_returns_the_best_strategy_it_evaluated(engine):
    optimizer = StrategyOptimizer(
        engine, race_laps=57, is_wet_race=False, risk_penalty=1.0, num_simulations=20
    )
    result = optimizer.optimize(n_trials=30)

    assert result["best_strategy"] == result["all_evaluated"][0]["strategy"]
    assert result["mean_time"] == pytest.approx(
        min(expected_time(e["strategy"]["stints"]) for e in result["all_evaluated"]), abs=0.01
    )


def test_auto_simulation_compares_every_tyre_order(engine):
    results = engine.simulate_gp_driver(race_laps=57, driver_id="VER", num_simulations=10)["results"]

    orders = {tuple(r["strategy"]["compounds"]) for r in results}
    assert len([o for o in orders if len(o) == 2]) == 4
    assert len([o for o in orders if len(o) == 3]) == 24
    assert results[0]["mean_time"] == pytest.approx(
        min(expected_time(r["strategy"]["stints"]) for r in results), abs=0.01
    )


def test_what_if_adds_the_pit_loss_on_the_lap_of_the_stop():
    strategy = Strategy(stints=[20, 37], compounds=["MEDIUM", "HARD"])
    driver = DriverContext(
        driver_id="VER", team_id="unknown", circuit_key="bahrain",
        regulation_era="ground_effect", track_temp=30.0, air_temp=25.0,
        actual_strategy=strategy, actual_total_time=0.0,
    )
    cumulative = simulate_driver_cumtime(
        KnownModel(), strategy, driver, PIT_LOSS, num_simulations=10,
        rng=np.random.default_rng(0),
    )
    lap_times = np.diff(cumulative, axis=1, prepend=0.0)

    assert lap_times[:, 19] == pytest.approx(BASE + 19 * WEAR_PER_LAP + PIT_LOSS, abs=0.01)
    assert lap_times[:, 20] == pytest.approx(BASE, abs=0.01)
    assert cumulative[:, -1] == pytest.approx(expected_time([20, 37]), abs=0.01)
