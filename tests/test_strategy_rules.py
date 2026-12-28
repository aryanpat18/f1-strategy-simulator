"""Tyre rules and the strategy generator."""

from collections import Counter
from itertools import product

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


def count_splits_per_order(race_laps):
    """Every legal order of up to three tyres, with its number of stint splits."""
    splits = Counter()
    for stops in (1, 2):
        for order in product(COMPOUND_MAX_STINT, repeat=stops + 1):
            if len(set(order)) < 2 or not set(order) <= {"SOFT", "MEDIUM", "HARD"}:
                continue
            for first in product(
                *(range(MIN_STINT_LAPS, COMPOUND_MAX_STINT[c] + 1) for c in order[:-1])
            ):
                last = race_laps - sum(first)
                splits[order] += MIN_STINT_LAPS <= last <= COMPOUND_MAX_STINT[order[-1]]
    return +splits


@pytest.mark.parametrize("race_laps", [44, 57, 70, 78])
@pytest.mark.parametrize("max_strategies", [60, 100])
def test_pool_gives_every_tyre_order_an_equal_share(race_laps, max_strategies):
    possible = count_splits_per_order(race_laps)
    pool = StrategyGenerator(race_laps).generate_strategies(
        max_stops=2, max_strategies=max_strategies
    )
    shares = Counter(tuple(s["compounds"]) for s in pool)

    assert len({(*s["compounds"], *s["stints"]) for s in pool}) == max_strategies
    assert set(shares) == set(possible)
    for order, share in shares.items():
        assert share == possible[order] or share >= max(shares.values()) - 1


def test_pool_smaller_than_the_number_of_orders_still_mixes_stops():
    pool = StrategyGenerator(57).generate_strategies(max_stops=2, max_strategies=20)

    assert len({tuple(s["compounds"]) for s in pool}) == 20
    assert {s["num_stops"] for s in pool} == {1, 2}


def test_pool_includes_the_longest_and_shortest_first_stints():
    pool = StrategyGenerator(57).generate_strategies(max_stops=2, max_strategies=100)
    first_stints = [s["stints"][0] for s in pool if s["compounds"] == ["HARD", "SOFT"]]

    assert (min(first_stints), max(first_stints)) == (37, 45)


def test_wet_races_only_use_wet_tyres():
    strategies = StrategyGenerator(50, is_wet_race=True).generate_strategies()

    assert strategies
    assert {c for s in strategies for c in s["compounds"]} <= {"INTERMEDIATE", "WET"}
