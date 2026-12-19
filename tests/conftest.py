"""Synthetic fixtures: a realistic-looking fake network so tests run offline in seconds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aqf import config


@pytest.fixture(scope="session")
def synthetic():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-01", "2024-04-30 23:00", freq="h")
    hours = idx.hour.to_numpy()
    daily = 25 + 15 * np.exp(-((hours - 8) ** 2) / 6) + 18 * np.exp(-((hours - 20) ** 2) / 8)
    wind = np.clip(10 + 4 * np.sin(np.arange(len(idx)) / 37) + rng.normal(0, 2, len(idx)), 0, None)
    rows = []
    for st in (4, 8, 11):
        level = daily * (1 + 0.1 * st / 10) * (14 / (wind + 4)) + rng.normal(0, 4, len(idx))
        rows.append(
            pd.DataFrame(
                {
                    "station": st,
                    "pollutant": "NO2",
                    "timestamp": idx,
                    "value": np.clip(level, 1, None),
                }
            )
        )
        rows.append(
            pd.DataFrame(
                {
                    "station": st,
                    "pollutant": "O3",
                    "timestamp": idx,
                    "value": np.clip(60 - level / 2, 1, None),
                }
            )
        )
    meas = pd.concat(rows, ignore_index=True).astype({"station": "int16", "value": "float32"})
    widx = pd.date_range("2024-01-01", "2024-05-02 23:00", freq="h")
    w = pd.DataFrame({"timestamp": widx})
    for v in config.WEATHER_VARS:
        w[v] = rng.normal(10, 3, len(widx))
    w.loc[: len(idx) - 1, "wind_speed_10m"] = wind
    w["wind_direction_10m"] = rng.uniform(0, 360, len(widx))
    return meas, w
