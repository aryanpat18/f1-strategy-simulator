"""
models/lap_table.py
====================

Every lap a race could contain, predicted in one model call.

A predicted lap depends only on the tyre, its age, the stint number and the
race lap. All plans for one race are therefore built from the same few thousand
laps, however many plans there are.
"""

from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd

Quantiles = Tuple[np.ndarray, np.ndarray, np.ndarray]


class LapTable:
    """
    Predicted laps for one race.

    Parameters
    ----------
    predict : function that takes a DataFrame of laps and returns p10, p50, p90
    race_laps : int
    stint_limits : longest stint to cover for each compound
    max_stints : highest stint number to cover
    inference_context : driver, track and other features shared by all laps
    """

    def __init__(
        self,
        predict: Callable[[pd.DataFrame], Quantiles],
        race_laps: int,
        stint_limits: Dict[str, int],
        max_stints: int,
        inference_context: Optional[Dict] = None,
    ):
        blocks = []
        for stint_number in range(1, max_stints + 1):
            # The first stint can only start with the race
            starts = np.arange(1 if stint_number == 1 else race_laps)
            for compound, limit in stint_limits.items():
                start, age = np.meshgrid(starts, np.arange(limit), indexing="ij")
                in_race = start + age < race_laps
                blocks.append(((compound, stint_number), start[in_race], age[in_race]))

        start = np.concatenate([block[1] for block in blocks])
        age = np.concatenate([block[2] for block in blocks])
        sizes = [len(block[1]) for block in blocks]
        lap_number = start + age + 1

        laps = pd.DataFrame({
            **(inference_context or {}),
            "tire_compound": np.repeat([key[0] for key, _, _ in blocks], sizes),
            "tire_age": age,
            "lap_number": lap_number,
            "race_progress": lap_number / race_laps,
            "fuel_load": (race_laps - lap_number).astype(float),
            "stint_number": np.repeat([key[1] for key, _, _ in blocks], sizes),
        })
        low, mode, high = triangle(*predict(laps))

        # Mean and variance of a triangular distribution
        mean = (low + mode + high) / 3
        variance = (
            low**2 + mode**2 + high**2 - low * mode - low * high - mode * high
        ) / 18

        self._triangles = {}
        self._totals = {}
        splits = np.cumsum(sizes)[:-1]
        columns = [np.split(values, splits) for values in (low, mode, high, mean, variance)]
        for (key, start, age), *values in zip(blocks, *columns):
            grids = []
            for column in values:
                grid = np.full((start.max() + 1, age.max() + 1), np.nan)
                grid[start, age] = column
                grids.append(grid)
            self._triangles[key] = grids[:3]
            self._totals[key] = [np.cumsum(grid, axis=1) for grid in grids[3:]]

    def stint(self, compound: str, stint_number: int, start_lap: int, laps: int) -> Quantiles:
        """Low, mode and high of each lap in a stint that starts after start_lap laps."""
        low, mode, high = (
            grid[start_lap, :laps] for grid in self._triangles[compound, stint_number]
        )
        return low, mode, high

    def stint_totals(
        self, compound: str, stint_number: int, start_laps: np.ndarray, laps: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Mean and variance of the total time of many stints."""
        mean, variance = self._totals[compound, stint_number]
        return mean[start_laps, laps - 1], variance[start_laps, laps - 1]


def triangle(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> Quantiles:
    """Order the predictions so they form a valid triangular distribution."""
    low = np.minimum(np.minimum(p10, p50), p90)
    high = np.maximum(np.maximum(p10, p50), p90)
    return low, np.clip(p50, low, high), high
