"""
models/optimization/strategy_optimizer.py
==========================================

Prescriptive optimization layer.

Finds the best race strategy under uncertainty in two steps:

1. Score every legal plan. All plans for a race are built from the same few
   thousand laps, so one model call covers them all (see models/lap_table.py).
   Lap times are independent, so the mean and spread of a race time are exact
   sums over its laps. A 57-lap race has about 10,000 one- and two-stop plans.
2. Run the Monte Carlo simulation on the best plans, always including the best
   one for each tyre order.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from models.lap_table import LapTable
from models.simulation_engine import SimulationEngine
from models.strategy_generator import StrategyGenerator


class StrategyOptimizer:
    """
    Finds the risk-aware best race strategy.

    Parameters
    ----------
    simulation_engine : SimulationEngine
    race_laps : int
    is_wet_race : bool
    risk_penalty : float
        Objective = mean_time + risk_penalty * std_time
    num_simulations : int
        Monte Carlo runs per simulated plan
    max_strategies : int
        How many of the best plans to simulate and return
    max_stops : int
        Max pit stops to consider
    inference_context : dict, optional
        Features shared by every lap, to condition predictions on a specific
        track and driver: {"circuit_key": "bahrain", "driver_id": "HAM"}
    """

    def __init__(
        self,
        simulation_engine: SimulationEngine,
        race_laps: int,
        is_wet_race: bool,
        risk_penalty: float,
        num_simulations: int,
        max_strategies: int = 100,
        max_stops: int = 2,
        inference_context: Optional[Dict] = None,
    ):
        self.simulation_engine = simulation_engine
        self.race_laps = race_laps
        self.risk_penalty = risk_penalty
        self.num_simulations = num_simulations
        self.max_strategies = max_strategies
        self.max_stops = max_stops
        self.inference_context = inference_context or {}

        self.generator = StrategyGenerator(race_laps=race_laps, is_wet_race=is_wet_race)
        self.compound_orders = self.generator.compound_orders(max_stops)

        if not self.compound_orders:
            raise ValueError(
                f"No valid strategies generated for {race_laps} laps "
                f"(is_wet_race={is_wet_race})."
            )

    # --------------------------------------------------
    # PUBLIC API
    # --------------------------------------------------

    def optimize(self) -> Dict:
        """Score every legal plan, simulate the best ones and rank them."""
        lap_table = self.simulation_engine.build_lap_table(
            self.generator, self.max_stops, self.inference_context
        )
        candidates, plans_scored = self._best_plans(lap_table)

        # One seed for all plans, so luck does not decide between close ones
        seed = np.random.randint(2**31)
        ranked = sorted(
            (self._simulate(plan, lap_table, seed) for plan in candidates),
            key=lambda result: result["objective"],
        )
        best = ranked[0]

        print(
            f"✅ Scored {plans_scored} plans, simulated {len(ranked)}. "
            f"Best: {'-'.join(best['strategy']['compounds'])} {best['strategy']['stints']} "
            f"— {best['mean_time']:.1f}s ± {best['std_time']:.1f}s"
        )

        return {
            "best_strategy": best["strategy"],
            "expected_time": best["objective"],
            "mean_time": best["mean_time"],
            "std_time": best["std_time"],
            "p10": best["p10"],
            "p50": best["p50"],
            "p90": best["p90"],
            "risk_penalty": self.risk_penalty,
            "trials": len(ranked),
            "strategies_evaluated": plans_scored,
            "all_evaluated": ranked,
        }

    # --------------------------------------------------
    # STEP 1: SCORE EVERY PLAN
    # --------------------------------------------------

    def _best_plans(self, lap_table: LapTable) -> Tuple[List[Dict], int]:
        """
        Return the max_strategies best plans and the number of plans scored.

        The best plan of each tyre order comes first, then the best of the rest.
        """
        best_of_order, others = [], []
        plans_scored = 0

        for compounds in self.compound_orders:
            stints, scores = self._score_order(compounds, lap_table)
            plans_scored += len(scores)

            for rank, i in enumerate(np.argsort(scores)[: self.max_strategies]):
                plan = {
                    "stints": stints[i].tolist(),
                    "compounds": list(compounds),
                    "num_stops": len(compounds) - 1,
                }
                (others if rank else best_of_order).append((scores[i], plan))

        ranked = [
            plan
            for group in (best_of_order, others)
            for _, plan in sorted(group, key=lambda scored: scored[0])
        ]
        return ranked[: self.max_strategies], plans_scored

    def _score_order(
        self, compounds: Tuple[str, ...], lap_table: LapTable
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Score every way to split the race between these tyres.

        Returns the stint lengths, one row per plan, and the objective of each.
        """
        limits = [self.generator.stint_limits()[c] for c in compounds]
        shortest = self.generator.min_stint_laps

        # Start from one empty plan and add a stint at a time
        stints = np.zeros((1, 0), dtype=int)
        done = np.zeros(1, dtype=int)
        mean = np.zeros(1)
        variance = np.zeros(1)

        for i, compound in enumerate(compounds):
            lengths = np.arange(shortest, limits[i] + 1)
            plan = np.repeat(np.arange(len(done)), len(lengths))
            stint = np.tile(lengths, len(done))

            # Keep the plans whose remaining stints can still finish the race
            laps_left = self.race_laps - done[plan] - stint
            later = limits[i + 1:]
            fits = (laps_left >= shortest * len(later)) & (laps_left <= sum(later))
            plan, stint = plan[fits], stint[fits]

            stint_mean, stint_variance = lap_table.stint_totals(
                compound, i + 1, done[plan], stint
            )
            stints = np.column_stack([stints[plan], stint])
            mean = mean[plan] + stint_mean
            variance = variance[plan] + stint_variance
            done = done[plan] + stint

        pit_time = self.simulation_engine.pit_loss_seconds * (len(compounds) - 1)
        return stints, mean + pit_time + self.risk_penalty * np.sqrt(variance)

    # --------------------------------------------------
    # STEP 2: SIMULATE THE BEST PLANS
    # --------------------------------------------------

    def _simulate(self, strategy: Dict, lap_table: LapTable, seed: int) -> Dict:
        times = self.simulation_engine._simulate_strategy_monte_carlo(
            strategy=strategy,
            race_laps=self.race_laps,
            num_simulations=self.num_simulations,
            lap_table=lap_table,
            seed=seed,
        )
        mean_time = float(np.mean(times))
        std_time = float(np.std(times))
        p10, p50, p90 = (float(p) for p in np.percentile(times, [10, 50, 90]))

        return {
            "strategy": strategy,
            "mean_time": mean_time,
            "std_time": std_time,
            "p10": p10,
            "p50": p50,
            "p90": p90,
            "objective": mean_time + self.risk_penalty * std_time,
        }


# --------------------------------------------------
# Pit loss DB lookup
# --------------------------------------------------


def get_pit_loss_for_event(
    event_name: str,
    db_engine,
    default: float = 22.0,
) -> float:
    """
    Look up track-specific pit loss from track_metrics table.
    Falls back to default if not found or DB unavailable.
    """
    if not event_name or db_engine is None:
        return default

    try:
        import pandas as pd
        result = pd.read_sql(
            "SELECT avg_pit_loss FROM track_metrics WHERE event_name = %(name)s",
            db_engine,
            params={"name": event_name},
        )
        if not result.empty and result["avg_pit_loss"].notna().any():
            pit_loss = float(result["avg_pit_loss"].iloc[0])
            print(f"  ↳ Pit loss for '{event_name}': {pit_loss:.2f}s (from DB)")
            return pit_loss
    except Exception as e:
        print(f"  ↳ Could not read pit loss from DB ({e}) — using default {default}s")

    return default
