"""Hourly weather for Madrid from Open-Meteo (free, no key).

* History (training): the archive API pinned to ERA5 (see ``config.WEATHER_ARCHIVE_MODEL``).
* Recent days + next days (serving): the forecast API, which also returns the last few days
  so the gap left by the archive's ~5 day publication delay is covered.

All timestamps are naive local time (Europe/Madrid), matching the air-quality data.
"""

from __future__ import annotations

import logging
import time
from datetime import date, timedelta

import pandas as pd
import requests

from . import config

log = logging.getLogger(__name__)


def _request(url: str, params: dict, retries: int = 8) -> pd.DataFrame:
    for attempt in range(retries):
        r = requests.get(url, params=params, timeout=120)
        if r.status_code == 429 and attempt < retries - 1:  # free tier: per-minute rate limit
            time.sleep(min(30 * (attempt + 1), 120))
            continue
        r.raise_for_status()
        hourly = r.json()["hourly"]
        df = pd.DataFrame(hourly).rename(columns={"time": "timestamp"})
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    raise RuntimeError("unreachable")


def _base_params(model: str) -> dict:
    lat, lon = config.MADRID_LATLON
    return {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(config.WEATHER_VARS),
        "timezone": config.TIMEZONE,
        # Pin the source explicitly: the archive's default ("best match") silently switches
        # between models over time, which shows up as train/serve skew.
        "models": model,
    }


def fetch_archive(start: date, end: date) -> pd.DataFrame:
    """Historical hourly weather, requested one year at a time."""
    frames, cur = [], start
    while cur <= end:
        stop = min(date(cur.year, 12, 31), end)
        log.info("weather archive %s..%s", cur, stop)
        params = _base_params(config.WEATHER_ARCHIVE_MODEL) | {
            "start_date": cur.isoformat(),
            "end_date": stop.isoformat(),
        }
        frames.append(_request(config.OPEN_METEO_ARCHIVE, params))
        cur = stop + timedelta(days=1)
        time.sleep(5)
    return pd.concat(frames, ignore_index=True)


def fetch_forecast(past_days: int = 10, forecast_days: int = 3) -> pd.DataFrame:
    """Recent days + forecast. Falls back to coarser ECMWF output if the 9 km feed fails."""
    params = _base_params(config.WEATHER_FORECAST_MODEL) | {
        "past_days": past_days,
        "forecast_days": forecast_days,
    }
    last_exc: Exception | None = None
    for model in (config.WEATHER_FORECAST_MODEL, "ecmwf_ifs025"):
        try:
            df = _request(config.OPEN_METEO_FORECAST, params | {"models": model})
            if df[config.WEATHER_VARS].notna().any().all():
                return df
        except requests.HTTPError as exc:
            last_exc = exc
            log.warning("forecast model %s failed: %s", model, exc)
    raise RuntimeError(f"no usable weather forecast: {last_exc}")


def build_weather(start: date, end: date, with_forecast: bool = True) -> pd.DataFrame:
    """Archive up to ``end``; the forecast API fills recent gaps and the next days."""
    archive = fetch_archive(start, end)
    frames = [archive]
    if with_forecast:
        try:
            frames.append(fetch_forecast())
        except requests.HTTPError as exc:  # forecast is optional for training
            log.warning("forecast API unavailable: %s", exc)
    df = pd.concat(frames, ignore_index=True)
    # Archive rows win where both exist; drop archive rows that are still empty (publication lag)
    df = df.dropna(subset=config.WEATHER_VARS, how="all")
    df = df.drop_duplicates("timestamp", keep="first").sort_values("timestamp")
    return df.reset_index(drop=True)
