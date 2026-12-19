"""Produce tonight's day-ahead forecast with the champion model.

The forecast is issued with pollution observed up to 23:00 of ``issue_date`` and covers the
24 hours of the following day. Output: ``forecasts/latest.json`` (served by the API and the
static dashboard) plus an append-only history used by monitoring.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

import pandas as pd

from . import config
from .features import build_dataset
from .train import load_models, predict

log = logging.getLogger(__name__)
FORECAST_DIR = config.ROOT / "forecasts"


def latest_complete_day(measurements: pd.DataFrame, min_coverage: float = 0.8) -> pd.Timestamp:
    """Last day whose 23:00 NO2 value is reported by at least ``min_coverage`` of stations."""
    no2 = measurements[measurements["pollutant"] == config.TARGET]
    n_st = no2["station"].nunique()
    late = no2[no2["timestamp"].dt.hour == 23].groupby("timestamp")["station"].nunique()
    ok = late[late >= min_coverage * n_st]
    return ok.index.max().normalize()


def make_forecast(
    measurements: pd.DataFrame,
    weather: pd.DataFrame,
    stations: pd.DataFrame | None = None,
    issue_date: pd.Timestamp | None = None,
) -> dict:
    models, meta = load_models()
    issue_date = issue_date or latest_complete_day(measurements)
    rows = build_dataset(
        measurements, weather, issue_days=pd.DatetimeIndex([issue_date]), with_target=False
    )
    if rows.empty:
        raise RuntimeError(f"no features could be built for {issue_date.date()}")
    if rows["temperature_2m"].isna().all():
        raise RuntimeError("weather forecast for the target day is missing")
    scored = predict(models, rows)
    names = {}
    if stations is not None:
        names = stations.set_index("station")["name"].to_dict()
    out = {
        "issued_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "issue_date": str(issue_date.date()),
        "target_date": str((issue_date + pd.Timedelta(days=1)).date()),
        "model_run_id": meta["run_id"],
        "model_trained_at": meta["trained_at"],
        "unit": "µg/m³",
        "pollutant": config.TARGET,
        "eu_hourly_limit": config.EU_HOURLY_LIMIT,
        "stations": [],
    }
    for st, g in scored.sort_values(["station", "hour"]).groupby("station"):
        out["stations"].append(
            {
                "station": int(st),
                "name": names.get(int(st), str(st)),
                "last_observed": _num(g["last_obs"].iloc[0]),
                "hours": [
                    {
                        "time": t.isoformat(),
                        "no2": round(float(p), 1),
                        "low": round(float(lo), 1),
                        "high": round(float(hi), 1),
                    }
                    for t, p, lo, hi in zip(
                        g["target_time"], g["pred"], g["q10"], g["q90"], strict=True
                    )
                ],
            }
        )
    return out


def _num(x) -> float | None:
    return None if pd.isna(x) else round(float(x), 1)


def save_forecast(forecast: dict) -> None:
    FORECAST_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(forecast, ensure_ascii=False, indent=1)
    (FORECAST_DIR / "latest.json").write_text(text, encoding="utf-8")
    hist = FORECAST_DIR / "history" / f"{forecast['target_date']}.json"
    hist.parent.mkdir(exist_ok=True)
    hist.write_text(text, encoding="utf-8")
    # copy for the static dashboard served by GitHub Pages
    site = config.SITE_DIR / "data"
    site.mkdir(parents=True, exist_ok=True)
    (site / "latest.json").write_text(text, encoding="utf-8")
