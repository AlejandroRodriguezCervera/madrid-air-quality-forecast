"""Feature engineering for the day-ahead forecast.

Forecasting set-up
------------------
Every night the model is *issued* with data up to 23:00 of day ``D`` and predicts NO2 for
each of the 24 hours of day ``D+1`` at every station (horizons 1..24 h). One training row is
``(station, issue day D, target hour k)``.

Everything is computed with day-shaped numpy arrays ``(days, 24, stations)`` so the whole
2019-today history (~1.7 M rows) is built in a couple of seconds and, crucially, the exact same
code path builds the single "tonight" batch used in production (no train/serve skew).

Leakage rules: features may only use pollution observed up to the issue time. Weather at the
target hour is used as-is: in training it is the observed reanalysis, in production it is the
Open-Meteo forecast (this optimistic assumption is documented in the README).
"""

from __future__ import annotations

import warnings

import holidays
import numpy as np
import pandas as pd

from . import config

CATEGORICAL = ["station"]
WEATHER_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_u",
    "wind_v",
    "surface_pressure",
    "boundary_layer_height",
    "shortwave_radiation",
    "precip_day_sum",
    "wind_day_mean",
    "blh_day_mean",
]
LAG_FEATURES = [
    "last_obs",
    "mean_last_3h",
    "mean_last_24h",
    "max_last_24h",
    "same_hour_today",
    "same_hour_last_week",
    "same_hour_mean_7d",
    "mean_last_7d",
    "city_mean_last_24h",
    "city_same_hour_today",
    "o3_city_mean_last_24h",
]
CALENDAR_FEATURES = [
    "hour",
    "dow",
    "month",
    "doy_sin",
    "doy_cos",
    "is_holiday",
    "is_weekend_or_holiday",
    "day_after_holiday",
]
FEATURES = CATEGORICAL + ["horizon"] + CALENDAR_FEATURES + LAG_FEATURES + WEATHER_FEATURES


def _day_cube(series: pd.DataFrame, days: pd.DatetimeIndex, stations: list[int]) -> np.ndarray:
    """Pivot long data to an array of shape (n_days, 24, n_stations)."""
    idx = pd.date_range(days[0], days[-1] + pd.Timedelta(hours=23), freq="h")
    wide = (
        series.pivot_table(index="timestamp", columns="station", values="value", aggfunc="mean")
        .reindex(index=idx, columns=stations)
        .to_numpy(dtype="float32")
    )
    return wide.reshape(len(days), 24, len(stations))


def _nanmean(a: np.ndarray, axis) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def _nanmax(a: np.ndarray, axis) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax(a, axis=axis)


def _rolling_days(cube: np.ndarray, window: int) -> np.ndarray:
    """Stack of the previous ``window`` days (inclusive), shape (window, days, 24, S)."""
    pad = np.full((window - 1, *cube.shape[1:]), np.nan, dtype=cube.dtype)
    padded = np.concatenate([pad, cube])
    return np.stack([padded[i : i + len(cube)] for i in range(window)])


def weather_cube(weather: pd.DataFrame, days: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Weather variables as arrays of shape (n_days, 24) aligned with ``days``."""
    idx = pd.date_range(days[0], days[-1] + pd.Timedelta(hours=23), freq="h")
    w = weather.set_index("timestamp").sort_index()
    w = w[~w.index.duplicated()].reindex(idx)
    rad = np.deg2rad(w["wind_direction_10m"])
    w["wind_u"] = -w["wind_speed_10m"] * np.sin(rad)
    w["wind_v"] = -w["wind_speed_10m"] * np.cos(rad)
    out = {c: w[c].to_numpy(dtype="float32").reshape(len(days), 24) for c in WEATHER_FEATURES[:9]}
    out["precip_day_sum"] = np.repeat(np.nansum(out["precipitation"], 1, keepdims=True), 24, 1)
    out["wind_day_mean"] = np.repeat(_nanmean(out["wind_speed_10m"], 1)[:, None], 24, 1)
    out["blh_day_mean"] = np.repeat(_nanmean(out["boundary_layer_height"], 1)[:, None], 24, 1)
    return out


def build_dataset(
    measurements: pd.DataFrame,
    weather: pd.DataFrame,
    stations: list[int] | None = None,
    issue_days: pd.DatetimeIndex | None = None,
    with_target: bool = True,
) -> pd.DataFrame:
    """Build one row per (station, issue day, target hour).

    ``issue_days`` defaults to every day in the data that has a following day.
    For production pass the single issue day (today) and ``with_target=False``.
    """
    no2 = measurements[measurements["pollutant"] == config.TARGET]
    o3 = measurements[measurements["pollutant"] == "O3"]
    stations = stations or sorted(no2["station"].unique().tolist())

    start = no2["timestamp"].min().normalize()
    last_day = no2["timestamp"].max().normalize()
    if issue_days is None:
        issue_days = pd.date_range(start + pd.Timedelta(days=7), last_day - pd.Timedelta(days=1))
    days = pd.date_range(
        min(start, issue_days[0] - pd.Timedelta(days=7)), issue_days[-1] + pd.Timedelta(days=1)
    )

    cube = _day_cube(no2, days, stations)  # (D, 24, S)
    o3_cube = _day_cube(o3, days, sorted(o3["station"].unique().tolist()) or stations)
    wx = weather_cube(weather, days)

    week = _rolling_days(cube, 7)  # (7, D, 24, S) days d-6..d
    feats: dict[str, np.ndarray] = {}
    n_days, _, n_st = cube.shape

    def per_station(x):  # (D, S) -> (D, 24, S) broadcast over target hour
        return np.broadcast_to(x[:, None, :], (n_days, 24, n_st))

    def per_hour(x):  # (D, 24) -> (D, 24, S)
        return np.broadcast_to(x[:, :, None], (n_days, 24, n_st))

    def per_day(x):  # (D,) -> (D, 24, S)
        return np.broadcast_to(x[:, None, None], (n_days, 24, n_st))

    # pollution observed up to issue time (day d, 23:00) ------------------------------
    feats["last_obs"] = per_station(cube[:, 23, :])
    feats["mean_last_3h"] = per_station(_nanmean(cube[:, 21:24, :], 1))
    feats["mean_last_24h"] = per_station(_nanmean(cube, 1))
    feats["max_last_24h"] = per_station(_nanmax(cube, 1))
    feats["same_hour_today"] = cube  # same clock hour on the issue day (lag 24 h)
    feats["same_hour_last_week"] = week[0]  # day d-6 = exactly 7 days before the target day
    feats["same_hour_mean_7d"] = _nanmean(week, 0)
    feats["mean_last_7d"] = per_station(_nanmean(week, (0, 2)))
    feats["city_mean_last_24h"] = per_day(_nanmean(cube, (1, 2)))
    feats["city_same_hour_today"] = per_hour(_nanmean(cube, 2))
    feats["o3_city_mean_last_24h"] = per_day(_nanmean(o3_cube, (1, 2)))

    # target-day exogenous features are indexed by d+1: shift them back one day ----------
    def next_day(x: np.ndarray) -> np.ndarray:
        pad = np.full_like(x[:1], np.nan)
        return np.concatenate([x[1:], pad])

    for name, arr in wx.items():
        if name in WEATHER_FEATURES:
            feats[name] = per_hour(next_day(arr))

    target_days = days + pd.Timedelta(days=1)
    years = range(days[0].year, days[-1].year + 2)
    md_holidays = holidays.country_holidays("ES", subdiv="MD", years=years)
    is_hol = np.array([d in md_holidays for d in target_days], dtype="float32")
    prev_hol = np.array([d in md_holidays for d in days], dtype="float32")
    dow = target_days.day_of_week.to_numpy()
    doy = target_days.day_of_year.to_numpy()
    feats["hour"] = per_hour(np.tile(np.arange(24, dtype="float32"), (n_days, 1)))
    feats["dow"] = per_day(dow.astype("float32"))
    feats["month"] = per_day(target_days.month.to_numpy().astype("float32"))
    feats["doy_sin"] = per_day(np.sin(2 * np.pi * doy / 365.25).astype("float32"))
    feats["doy_cos"] = per_day(np.cos(2 * np.pi * doy / 365.25).astype("float32"))
    feats["is_holiday"] = per_day(is_hol)
    feats["is_weekend_or_holiday"] = per_day(np.maximum(is_hol, (dow >= 5).astype("float32")))
    feats["day_after_holiday"] = per_day(prev_hol)
    feats["horizon"] = per_hour(np.tile(np.arange(1, 25, dtype="float32"), (n_days, 1)))
    feats["station"] = np.broadcast_to(np.array(stations)[None, None, :], (n_days, 24, n_st))
    if with_target:
        feats["target"] = next_day(cube)

    # select issue days and flatten ----------------------------------------------------
    sel = days.get_indexer(issue_days)
    if (sel < 0).any():
        raise ValueError("issue days outside data range")
    flat = {k: np.ascontiguousarray(v[sel]).reshape(-1) for k, v in feats.items()}
    df = pd.DataFrame(flat)
    df.insert(0, "issue_date", np.repeat(issue_days.to_numpy(), 24 * n_st))
    df["target_time"] = (
        df["issue_date"] + pd.to_timedelta(1, "D") + pd.to_timedelta(df["hour"], "h")
    )
    df["station"] = df["station"].astype("int16")
    if with_target:
        df = df.dropna(subset=["target"])
    # drop rows where the station had no data at all in the previous week
    df = df.dropna(subset=["mean_last_7d"])
    return df.reset_index(drop=True)
