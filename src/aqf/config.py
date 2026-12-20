"""Central configuration: paths, data sources and modelling constants."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("AQF_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
SITE_DIR = ROOT / "docs"
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlruns' / 'mlflow.db'}")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

# --- Data sources (all public, no API key) -------------------------------------------------
CKAN_API = "https://datos.madrid.es/api/3/action/package_show"
HOURLY_DATASET = "201200-0-calidad-aire-horario"  # validated hourly data, one file per year
STATIONS_DATASET = "212629-0-estaciones-control-aire"
REALTIME_LAST30_CSV = (
    "https://ciudadesabiertas.madrid.es/dynamicAPI/API/query/calair_tiemporeal_ult.csv"
    "?pageSize=5000"
)
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
MADRID_LATLON = (40.4168, -3.7038)
TIMEZONE = "Europe/Madrid"

# --- Pollutant codes used by Madrid's network ("MAGNITUD") ---------------------------------
POLLUTANTS = {8: "NO2", 9: "PM25", 10: "PM10", 14: "O3"}
TARGET = "NO2"

# History from ERA5 (one consistent reanalysis since 1940), forecasts from ECMWF IFS.
# The Open-Meteo archive of operational IFS / "best match" has a step change in 10 m wind at
# the start of 2025 (~10.6 -> ~8 km/h over Madrid) that ERA5 does not show; training on it
# biases the model. ERA5 levels match today's IFS forecasts. See README, decision 3.
WEATHER_ARCHIVE_MODEL = "era5"
WEATHER_FORECAST_MODEL = "ecmwf_ifs"
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "boundary_layer_height",
    "shortwave_radiation",
]

# --- Modelling ------------------------------------------------------------------------------
FIRST_YEAR = 2019
HORIZON_HOURS = 24  # forecast every hour of the next day, issued at the end of the current day
EU_HOURLY_LIMIT = 200  # µg/m3, EU / Spanish hourly NO2 limit value
