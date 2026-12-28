"""Tyre rules and the strategy generator."""

import pytest

from models.strategy_generator import COMPOUND_MAX_STINT, MIN_STINT_LAPS, StrategyGenerator
from models.tire_rules import validate_compound_rule, validate_strategy


@pytest.mark.parametrize(
    "compounds, allowed",
    [
        (["MEDIUM", "HARD"], True),
        (["SOFT", "SOFT", "HARD"], True),
        (["HARD", "HARD"], False),
        (["INTERMEDIATE", "INTERMEDIATE"], True),
        (["INTERMEDIATE", "MEDIUM"], True),
    ],
)
def test_dry_races_need_two_compounds(compounds, allowed):
    assert validate_compound_rule(compounds) is allowed


@pytest.mark.parametrize(
    "strategy",
    [
        {"stints": [57], "compounds": ["MEDIUM", "HARD"]},
        {"stints": [0, 0], "compounds": ["MEDIUM", "HARD"]},
        {"compounds": ["MEDIUM", "HARD"]},
    ],
)
def test_malformed_strategies_are_rejected(strategy):
    assert not validate_strategy(strategy)


@pytest.mark.parametrize("race_laps", [44, 57, 70])
def test_generated_dry_strategies_follow_the_rules(race_laps):
    strategies = StrategyGenerator(race_laps).generate_strategies(
        max_stops=2, max_strategies=100_000
    )

    assert {s["num_stops"] for s in strategies} == {1, 2}
    for s in strategies:
        assert sum(s["stints"]) == race_laps
        assert len(s["stints"]) == len(s["compounds"]) == s["num_stops"] + 1
        assert len(set(s["compounds"])) >= 2
        for laps, compound in zip(s["stints"], s["compounds"]):
            assert MIN_STINT_LAPS <= laps <= COMPOUND_MAX_STINT[compound]


def test_wet_races_only_use_wet_tyres():
    strategies = StrategyGenerator(50, is_wet_race=True).generate_strategies()

    assert strategies
    assert {c for s in strategies for c in s["compounds"]} <= {"INTERMEDIATE", "WET"}
