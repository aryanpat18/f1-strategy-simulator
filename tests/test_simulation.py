"""Monte Carlo simulation, checked with a lap-time model whose answers are known."""

import numpy as np
import pytest

from models.optimization.strategy_optimizer import StrategyOptimizer
from models.post_race.counterfactual import DriverContext, Strategy, simulate_driver_cumtime
from models.simulation_engine import SC_PACE_FACTOR, SimulationEngine
from models.strategy_generator import StrategyGenerator
from models.tire_rules import validate_strategy

BASE = 90.0
WEAR_PER_LAP = 0.1
PIT_LOSS = 22.0
SC_LAP_TIME = 140.0
SC_PIT_LOSS = 12.0


class KnownModel:
    """Every lap takes 90 s plus 0.1 s per lap of tyre age, almost without noise."""

    def predict_quantiles_batch(self, df):
        p50 = BASE + WEAR_PER_LAP * df["tire_age"].to_numpy(dtype=float)
        return p50 - 1e-6, p50, p50 + 1e-6


class TyreModel:
    """Softer tyres are faster but wear out sooner. Laps vary by up to `spread` seconds."""

    PACE = {"SOFT": 88.5, "MEDIUM": 89.6, "HARD": 90.0}
    WEAR = {"SOFT": 0.12, "MEDIUM": 0.06, "HARD": 0.03}

    def __init__(self, **spread):
        self.spread = {"SOFT": 1e-6, "MEDIUM": 1e-6, "HARD": 1e-6, **spread}

    def predict_quantiles_batch(self, df):
        tyre = df["tire_compound"]
        p50 = (tyre.map(self.PACE) + tyre.map(self.WEAR) * df["tire_age"]).to_numpy(dtype=float)
        spread = tyre.map(self.spread).to_numpy(dtype=float)
        return p50 - spread, p50, p50 + spread

    def race_time(self, strategy):
        stints = list(zip(strategy["stints"], strategy["compounds"]))
        driving = sum(self.PACE[c] * n + self.WEAR[c] * n * (n - 1) / 2 for n, c in stints)
        return driving + PIT_LOSS * (len(stints) - 1)

    def race_spread(self, strategy):
        """Standard deviation of the race time. A lap's variance is spread squared / 6."""
        stints = zip(strategy["stints"], strategy["compounds"])
        return sum(n * self.spread[c] ** 2 / 6 for n, c in stints) ** 0.5


class EveryFeatureModel:
    """Every lap feature changes the lap time by a different amount."""

    def predict_quantiles_batch(self, df):
        p50 = (
            90.0
            + df["tire_compound"].map({"SOFT": 0.0, "MEDIUM": 0.5, "HARD": 1.1})
            + 0.07 * df["tire_age"]
            + 0.011 * df["lap_number"]
            + 0.9 * df["race_progress"]
            + 0.023 * df["fuel_load"]
            + 0.31 * df["stint_number"]
            + df["driver_id"].map({"VER": 0.0, "HAM": 0.2})
        ).to_numpy(dtype=float)
        return p50 - 1e-6, p50, p50 + 1e-6


def expected_time(stints):
    driving = sum(BASE * n + WEAR_PER_LAP * n * (n - 1) / 2 for n in stints)
    return driving + PIT_LOSS * (len(stints) - 1)


def expected_time_with_safety_car(stints, slow_laps, slow_lap_time=SC_LAP_TIME):
    total, lap = 0.0, 0
    for stint in stints:
        for age in range(stint):
            lap += 1
            total += slow_lap_time if lap in slow_laps else BASE + WEAR_PER_LAP * age
        if lap < sum(stints):
            total += SC_PIT_LOSS if lap in slow_laps else PIT_LOSS
    return total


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


def every_legal_plan(race_laps):
    return StrategyGenerator(race_laps).generate_strategies(max_stops=2, max_strategies=100_000)


def optimizer_for(model, race_laps=57, risk_penalty=1.0, max_strategies=100):
    return StrategyOptimizer(
        SimulationEngine(model, pit_loss_seconds=PIT_LOSS), race_laps=race_laps,
        is_wet_race=False, risk_penalty=risk_penalty, num_simulations=50,
        max_strategies=max_strategies,
    )


def optimize(model, *args, **options):
    return optimizer_for(model, *args, **options).optimize()


def test_plans_are_scored_by_race_time_and_spread():
    model = TyreModel(SOFT=1.0, MEDIUM=0.5, HARD=0.2)
    optimizer = optimizer_for(model, risk_penalty=2.0)
    table = optimizer.simulation_engine.build_lap_table(optimizer.generator, max_stops=2)
    plans, plans_scored = optimizer._best_plans(table)

    def score(plan):
        return model.race_time(plan) + 2.0 * model.race_spread(plan)

    every_plan = every_legal_plan(57)
    best_of_order = {}
    for plan in every_plan:
        order = tuple(plan["compounds"])
        best_of_order[order] = min(best_of_order.get(order, np.inf), score(plan))
    others = sorted(score(plan) for plan in every_plan if plan not in plans[:28])

    assert plans_scored == len(every_plan)
    assert [score(plan) for plan in plans[:28]] == pytest.approx(sorted(best_of_order.values()))
    assert [score(plan) for plan in plans[28:]] == pytest.approx(others[:72])


@pytest.mark.parametrize("race_laps", [44, 57, 78])
def test_optimizer_finds_the_best_of_all_legal_plans(race_laps):
    model = TyreModel()
    every_plan = every_legal_plan(race_laps)
    best = min(every_plan, key=model.race_time)
    result = optimize(model, race_laps)

    assert result["strategies_evaluated"] == len(every_plan)
    assert model.race_time(result["best_strategy"]) == pytest.approx(model.race_time(best))
    assert result["mean_time"] == pytest.approx(model.race_time(best), abs=0.01)


def test_optimizer_returns_the_best_plan_of_every_tyre_order():
    model = TyreModel()
    best_times = {}
    for plan in every_legal_plan(57):
        order = tuple(plan["compounds"])
        best_times[order] = min(best_times.get(order, np.inf), model.race_time(plan))
    returned = {}
    for result in optimize(model)["all_evaluated"]:
        returned.setdefault(tuple(result["strategy"]["compounds"]), result["mean_time"])

    assert len(best_times) == 28
    assert returned == pytest.approx(best_times, abs=0.01)


def test_risk_penalty_avoids_unpredictable_tyres():
    # SOFT is part of the fastest plan, but its laps vary by up to 3 s either way.
    model = TyreModel(SOFT=3.0)

    assert "SOFT" in optimize(model, risk_penalty=0.0)["best_strategy"]["compounds"]
    assert "SOFT" not in optimize(model, risk_penalty=5.0)["best_strategy"]["compounds"]


def test_optimizer_does_not_let_luck_choose_the_plan():
    model = TyreModel(SOFT=0.5, MEDIUM=0.5, HARD=0.5)
    fastest = min(model.race_time(plan) for plan in every_legal_plan(57))

    # Several plans can tie for fastest, such as SOFT-HARD and HARD-SOFT.
    for _ in range(5):
        assert model.race_time(optimize(model)["best_strategy"]) == pytest.approx(fastest)


def test_lap_table_gives_the_same_race_time_as_separate_predictions():
    engine = SimulationEngine(EveryFeatureModel(), pit_loss_seconds=PIT_LOSS)
    strategy = {"stints": [15, 24, 18], "compounds": ["SOFT", "HARD", "MEDIUM"]}
    table = engine.build_lap_table(StrategyGenerator(57), 2, {"driver_id": "HAM"})

    separate = engine._simulate_strategy_monte_carlo(
        strategy, num_simulations=10, inference_context={"driver_id": "HAM"}
    )
    from_table = engine._simulate_strategy_monte_carlo(
        strategy, num_simulations=10, race_laps=57, lap_table=table
    )

    assert from_table.mean() == pytest.approx(separate.mean(), abs=0.001)


def test_auto_simulation_compares_every_tyre_order(engine):
    results = engine.simulate_gp_driver(race_laps=57, driver_id="VER", num_simulations=10)["results"]

    orders = {tuple(r["strategy"]["compounds"]) for r in results}
    assert len([o for o in orders if len(o) == 2]) == 4
    assert len([o for o in orders if len(o) == 3]) == 24
    assert results[0]["mean_time"] == pytest.approx(
        min(expected_time(r["strategy"]["stints"]) for r in results), abs=0.01
    )


@pytest.mark.parametrize(
    "stints, compounds, sc_lap, slow_laps, pit_stints",
    [
        # The stop on lap 15 comes before the safety car, so it costs the full 22 s.
        ([15, 21, 21], ["SOFT", "HARD", "MEDIUM"], 30, {30, 31, 32}, [15, 15, 27]),
        # Staying out still stops on lap 30, behind the safety car.
        ([30, 27], ["MEDIUM", "HARD"], 29, {29, 30, 31}, [29, 28]),
        # The race ends behind the safety car.
        ([27, 30], ["MEDIUM", "HARD"], 56, {56, 57}, [27, 29, 1]),
    ],
)
def test_safety_car_slows_its_laps_and_only_its_stops_are_cheaper(
    engine, stints, compounds, sc_lap, slow_laps, pit_stints
):
    result = engine.simulate_safety_car_scenario(
        {"stints": stints, "compounds": compounds, "num_stops": len(stints) - 1},
        sc_lap=sc_lap, num_simulations=20, sc_laps=3,
        sc_pit_loss_seconds=SC_PIT_LOSS, sc_neutralised_time=SC_LAP_TIME,
    )
    stay_out = expected_time_with_safety_car(stints, slow_laps)
    pit = expected_time_with_safety_car(pit_stints, slow_laps)

    assert result["pit_under_sc"]["strategy"]["stints"] == pit_stints
    assert result["stay_out"]["mean_time"] == pytest.approx(stay_out, abs=0.01)
    assert result["pit_under_sc"]["mean_time"] == pytest.approx(pit, abs=0.01)
    assert result["time_delta"] == pytest.approx(stay_out - pit, abs=0.02)
    assert result["recommendation"] == ("PIT" if pit < stay_out else "STAY OUT")


def test_safety_car_laps_are_slower_than_racing_laps_by_default(engine):
    stints = [30, 27]
    result = engine.simulate_safety_car_scenario(
        {"stints": stints, "compounds": ["MEDIUM", "HARD"], "num_stops": 1},
        sc_lap=20, num_simulations=20,
    )
    normal_laps = [BASE + WEAR_PER_LAP * age for stint in stints for age in range(stint)]
    slow_lap = SC_PACE_FACTOR * np.median(normal_laps)

    assert slow_lap > max(normal_laps)
    assert result["stay_out"]["mean_time"] == pytest.approx(
        expected_time_with_safety_car(stints, {20, 21, 22}, slow_lap), abs=0.01
    )


@pytest.mark.parametrize(
    "stints, compounds, sc_lap, pit_compounds",
    [
        ([20, 37], ["MEDIUM", "HARD"], 10, ["MEDIUM", "HARD"]),
        # HARD would be the normal choice here, but the race needs a second compound.
        ([30, 27], ["HARD", "MEDIUM"], 20, ["HARD", "MEDIUM"]),
        ([37, 20], ["HARD", "SOFT"], 32, ["HARD", "MEDIUM"]),
        # MEDIUM would be the normal choice here. SOFT can last the 16 laps.
        ([30, 14], ["MEDIUM", "HARD"], 28, ["MEDIUM", "SOFT"]),
    ],
)
def test_stop_under_the_safety_car_keeps_the_race_legal(
    engine, stints, compounds, sc_lap, pit_compounds
):
    result = engine.simulate_safety_car_scenario(
        {"stints": stints, "compounds": compounds, "num_stops": 1},
        sc_lap=sc_lap, num_simulations=20,
    )
    strategy = result["pit_under_sc"]["strategy"]

    assert strategy["compounds"] == pit_compounds
    assert strategy["stints"] == [sc_lap, sum(stints) - sc_lap]
    assert validate_strategy(strategy)


def test_safety_car_on_the_planned_stop_changes_nothing(engine):
    result = engine.simulate_safety_car_scenario(
        {"stints": [20, 37], "compounds": ["MEDIUM", "HARD"], "num_stops": 1},
        sc_lap=20, num_simulations=20,
    )

    assert result["time_delta"] == 0
    assert result["recommendation"] == "STAY OUT"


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
