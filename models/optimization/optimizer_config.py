"""
models/optimization/optimizer_config.py
========================================

Configuration dataclass for the StrategyOptimizer.

Fields
------
num_simulations : int
    Monte Carlo simulations run for each of the best plans.
    Higher = more accurate but slower. 200-500 is a good range.

risk_penalty : float
    Weight applied to the standard deviation of race times in the
    objective function:  objective = mean_time + risk_penalty * std_time
    0.0 = pure time optimisation (aggressive)
    1.0 = balanced time + consistency (default)
    2.0+ = heavily penalise variance (conservative)

max_strategies : int
    How many of the best plans to simulate and return. Every legal plan
    is scored first, so this does not limit the search. Keep it above the
    number of legal tyre orders (up to 30 with two stops), so that the
    results include the best plan for each order.

max_stops : int
    Maximum number of pit stops to consider. 2 covers the vast majority
    of F1 races. Set to 3 for street circuits with high degradation.
"""

from dataclasses import dataclass


@dataclass
class OptimizerConfig:
    num_simulations: int = 300
    risk_penalty: float = 1.0
    max_strategies: int = 100
    max_stops: int = 2
