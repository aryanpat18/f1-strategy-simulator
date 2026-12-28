from functools import lru_cache
from itertools import product
from typing import Dict, List, Tuple

from models.tire_rules import validate_compound_rule

# -----------------------------
# Configuration / Constants
# -----------------------------

DRY_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
WET_COMPOUNDS = ["INTERMEDIATE", "WET"]

MIN_STINT_LAPS = 5

# Compound-specific maximum stint lengths (realistic F1 limits).
# Softs degrade fast, especially on heavy fuel at race start.
# Hards can run very long stints. Inters/wets vary by conditions.
COMPOUND_MAX_STINT = {
    "SOFT": 20,
    "MEDIUM": 30,
    "HARD": 45,
    "INTERMEDIATE": 30,
    "WET": 25,
}

# Global fallback (only used for unknown compounds)
MAX_STINT_LAPS = 45


# -----------------------------
# Core Strategy Generator
# -----------------------------

class StrategyGenerator:
    """
    Generates valid F1 race strategies for a given race and driver.
    Enforces:
      - FIA mandatory two-compound rule (dry races)
      - Compound-specific stint length limits (SOFT ≤ 20, MEDIUM ≤ 30, HARD ≤ 45)
      - Race distance coverage (stints must sum to race_laps)
    """

    def __init__(
        self,
        race_laps: int,
        is_wet_race: bool = False,
        min_stint_laps: int = MIN_STINT_LAPS,
    ):
        self.race_laps = race_laps
        self.is_wet_race = is_wet_race
        self.min_stint_laps = min_stint_laps

        self.allowed_compounds = (
            WET_COMPOUNDS if self.is_wet_race else DRY_COMPOUNDS
        )

    # -----------------------------
    # Public API
    # -----------------------------

    def generate_strategies(
        self,
        max_stops: int = 2,
        max_strategies: int = 50,
    ) -> List[Dict]:
        """
        Generate up to max_strategies valid race strategies.

        Every compound order that can cover the distance gets an equal share
        of the pool. Orders with fewer stint splits than their share are listed
        in full and leave the rest to the others. If there are more orders than
        places, the orders are picked evenly from one-stops to max_stops.

        The same race always gives the same pool.
        """
        orders = []
        for compounds in self.compound_orders(max_stops):
            limits = tuple(self._compound_max(c) for c in compounds)
            split_count = _count_splits(limits, self.race_laps, self.min_stint_laps)
            orders.append((compounds, limits, split_count))

        if max_strategies < len(orders):
            orders = [orders[i] for i in _spread(len(orders), max_strategies)]

        shares = _share_places(max_strategies, [count for _, _, count in orders])

        return [
            {
                "stints": _nth_split(limits, self.race_laps, self.min_stint_laps, i),
                "compounds": list(compounds),
                "num_stops": len(compounds) - 1,
            }
            for (compounds, limits, count), share in zip(orders, shares)
            for i in _spread(count, share)
        ]

    def compound_orders(self, max_stops: int) -> List[Tuple[str, ...]]:
        """List every legal compound order that can cover the race distance."""
        orders = []
        for num_stops in range(1, max_stops + 1):
            for compounds in product(self.allowed_compounds, repeat=num_stops + 1):
                # Dry races need at least two different dry compounds
                if not self.is_wet_race and not validate_compound_rule(list(compounds)):
                    continue
                limits = tuple(self._compound_max(c) for c in compounds)
                if _count_splits(limits, self.race_laps, self.min_stint_laps):
                    orders.append(compounds)
        return orders

    def stint_limits(self) -> Dict[str, int]:
        """Return the longest allowed stint for each compound in this race."""
        return {c: self._compound_max(c) for c in self.allowed_compounds}

    # -----------------------------
    # Internal Helpers
    # -----------------------------

    def _compound_max(self, compound: str) -> int:
        """Return max stint length for a given compound."""
        return COMPOUND_MAX_STINT.get(compound, MAX_STINT_LAPS)

    def _is_valid_strategy(self, strategy: Dict) -> bool:
        """
        Full validation (used as a safety check).
        """
        # 1. Mandatory two-compound rule in dry races
        if not self.is_wet_race:
            if not validate_compound_rule(strategy["compounds"]):
                return False

        # 2. Compound-specific stint length check
        for stint_laps, compound in zip(strategy["stints"], strategy["compounds"]):
            if stint_laps < self.min_stint_laps:
                return False
            if stint_laps > self._compound_max(compound):
                return False

        # 3. Must cover exact race distance
        if sum(strategy["stints"]) != self.race_laps:
            return False

        return True


# -----------------------------
# Pool helpers
# -----------------------------

@lru_cache(maxsize=10_000)
def _count_splits(limits: Tuple[int, ...], laps: int, min_stint: int) -> int:
    """Count the ways to split laps into stints within each stint's limit."""
    if len(limits) == 1:
        return int(min_stint <= laps <= limits[0])
    return sum(
        _count_splits(limits[1:], laps - stint, min_stint)
        for stint in range(min_stint, limits[0] + 1)
    )


def _nth_split(limits: Tuple[int, ...], laps: int, min_stint: int, n: int) -> List[int]:
    """Return split n of those _count_splits counts, shortest first stint first."""
    stints = []
    while len(limits) > 1:
        limits = limits[1:]
        stint = min_stint
        while n >= _count_splits(limits, laps - stint, min_stint):
            n -= _count_splits(limits, laps - stint, min_stint)
            stint += 1
        stints.append(stint)
        laps -= stint
    return stints + [laps]


def _spread(count: int, picks: int) -> List[int]:
    """Pick evenly spaced positions from range(count), including both ends."""
    if picks <= 0:
        return []
    if picks == 1:
        return [(count - 1) // 2]
    return [i * (count - 1) // (picks - 1) for i in range(picks)]


def _share_places(places: int, sizes: List[int]) -> List[int]:
    """Deal places out one at a time, skipping groups that are already full."""
    shares = [0] * len(sizes)
    while places > 0:
        open_groups = [i for i, size in enumerate(sizes) if shares[i] < size][:places]
        if not open_groups:
            break
        for i in open_groups:
            shares[i] += 1
        places -= len(open_groups)
    return shares
