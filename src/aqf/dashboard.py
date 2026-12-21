"""Export the JSON files that power the static dashboard in ``docs/``.

* ``model.json``   written after every training run: holdout metrics, baselines, error by
  horizon / station / hour, feature importance, daily observed-vs-forecast for every station
  over the holdout, the city-wide annual trend and the history of training runs.
* ``recent.json``  written every night: the last 14 days of hourly observations per station and
  the forecasts that were published for those days, so the page can show real vs predicted.
* ``stations.json`` station names, type and coordinates for the map.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

WHO_24H_GUIDELINE = 25  # µg/m³, WHO 2021 air-quality guideline, 24-hour mean
WHO_ANNUAL_GUIDELINE = 10  # µg/m³, WHO 2021, annual mean
EU_ANNUAL_LIMIT = 40  # µg/m³, current EU / Spanish annual limit value
EU_ANNUAL_LIMIT_2030 = 20  # µg/m³, EU Directive 2024/2881 annual limit from 2030


def _site() -> Path:
    path = config.SITE_DIR / "data"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write(name: str, obj) -> None:
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=_default)
    (_site() / name).write_text(text, encoding="utf-8")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else round(float(o), 2)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    raise TypeError(type(o))


def _records(df: pd.DataFrame, digits: int = 2) -> list[dict]:
    out = df.copy()
    for c in out.select_dtypes("number"):
        out[c] = out[c].round(digits)
    for c in out.select_dtypes("datetime"):
        out[c] = out[c].dt.strftime("%Y-%m-%d")
    return json.loads(out.to_json(orient="records"))


def export_stations(stations: pd.DataFrame) -> None:
    cols = ["station", "name", "type", "lat", "lon"]
    _write("stations.json", _records(stations[stations["measures_no2"]][cols], 6))


def export_model(
    scored: pd.DataFrame,
    by_h: pd.DataFrame,
    by_s: pd.DataFrame,
    imp: pd.DataFrame,
    result: dict,
    dataset: pd.DataFrame,
) -> None:
    """Everything the 'model' section of the dashboard needs, from one training run."""
    s = scored.assign(day=scored["target_time"].dt.normalize())
    daily = (
        s.groupby(["station", "day"])
        .agg(
            obs=("target", "mean"),
            pred=("pred", "mean"),
            lo=("q10", "mean"),
            hi=("q90", "mean"),
            obs_max=("target", "max"),
            pred_max=("pred", "max"),
        )
        .reset_index()
    )
    by_hour = (
        s.assign(
            abs_err=(s["pred"] - s["target"]).abs(),
            abs_err_p=(s["same_hour_today"] - s["target"]).abs(),
        )
        .groupby("hour")[["abs_err", "abs_err_p", "target", "pred"]]
        .mean()
        .reset_index()
        .rename(
            columns={
                "abs_err": "model_mae",
                "abs_err_p": "persistence_mae",
                "target": "obs_mean",
                "pred": "pred_mean",
            }
        )
    )
    # city-wide context: annual mean NO2 at the network (observed targets of the dataset)
    yearly = dataset.assign(year=dataset["target_time"].dt.year)
    trend = yearly.groupby("year")["target"].mean().reset_index(name="no2_mean")
    trend = trend[trend["year"] >= config.FIRST_YEAR]
    by_type = (
        yearly.merge(_station_types(), on="station", how="left")
        .groupby(["year", "type"])["target"]
        .mean()
        .reset_index(name="no2_mean")
    )

    history = _append_history(result)
    imp = imp.assign(share=imp["gain"] / imp["gain"].sum())
    _write(
        "model.json",
        {
            "run_id": result["run_id"],
            "trained_at": result["trained_at"],
            "data_until": result["data_until"],
            "test_start": result["test_start"],
            "test_end": str(s["day"].max().date()),
            "metrics": result["metrics"],
            "gate": result["gate_report"],
            "promoted": result["promoted"],
            "by_horizon": _records(by_h),
            "by_station": _records(by_s),
            "by_hour": _records(by_hour),
            "importance": _records(imp[["feature", "share"]].head(20), 4),
            "daily": _records(daily),
            "trend": _records(trend),
            "trend_by_type": _records(by_type),
            "history": history,
            "thresholds": _thresholds(),
        },
    )


def _station_types() -> pd.DataFrame:
    path = config.DATA_DIR / "stations.csv"
    if not path.exists():
        return pd.DataFrame({"station": pd.Series(dtype="int16"), "type": []})
    st = pd.read_csv(path)[["station", "type"]]
    return st.astype({"station": "int16"})


def _append_history(result: dict) -> list[dict]:
    path = config.REPORTS_DIR / "training_history.csv"
    m = result["metrics"]
    row = {
        "run_id": result["run_id"][:8],
        "trained_at": result["trained_at"],
        "test_start": result["test_start"],
        "mae": m["model_mae"],
        "persistence_mae": m["persistence_24h_mae"],
        "best_baseline_mae": min(
            m[f"{b}_mae"] for b in ("persistence_24h", "seasonal_naive_7d", "mean_same_hour_7d")
        ),
        "coverage_80": m.get("coverage_80"),
        "promoted": result["promoted"],
    }
    hist = pd.read_csv(path) if path.exists() else pd.DataFrame()
    hist = pd.concat([hist, pd.DataFrame([row])], ignore_index=True)
    hist = hist.drop_duplicates("run_id", keep="last")
    path.parent.mkdir(parents=True, exist_ok=True)
    hist.to_csv(path, index=False)
    return _records(hist, 3)


def _thresholds() -> dict:
    return {
        "eu_hourly_limit": config.EU_HOURLY_LIMIT,
        "who_24h_guideline": WHO_24H_GUIDELINE,
        "who_annual_guideline": WHO_ANNUAL_GUIDELINE,
        "eu_annual_limit": EU_ANNUAL_LIMIT,
        "eu_annual_limit_2030": EU_ANNUAL_LIMIT_2030,
    }


def export_recent(measurements: pd.DataFrame, forecast_dir: Path, days: int = 14) -> None:
    """Hourly observations of the last ``days`` days and the forecasts issued for them."""
    no2 = measurements[measurements["pollutant"] == config.TARGET]
    end = no2["timestamp"].max()
    start = end.normalize() - pd.Timedelta(days=days - 1)
    obs = no2[no2["timestamp"] >= start]
    out: dict[str, dict] = {}
    for st, g in obs.groupby("station"):
        out[str(int(st))] = {
            "obs": [
                [t.strftime("%Y-%m-%dT%H"), round(float(v), 1)]
                for t, v in zip(g["timestamp"], g["value"], strict=True)
            ],
            "fc": [],
        }
    for path in sorted((forecast_dir / "history").glob("*.json")):
        fc = json.loads(path.read_text(encoding="utf-8"))
        if pd.Timestamp(fc["target_date"]) < start:
            continue
        for st in fc["stations"]:
            rec = out.setdefault(str(st["station"]), {"obs": [], "fc": []})
            rec["fc"] += [[h["time"][:13], h["no2"], h["low"], h["high"]] for h in st["hours"]]
    city = obs.groupby("timestamp")["value"].mean()
    _write(
        "recent.json",
        {
            "start": start.strftime("%Y-%m-%d"),
            "end": end.strftime("%Y-%m-%dT%H"),
            "stations": out,
            "city": [[t.strftime("%Y-%m-%dT%H"), round(float(v), 1)] for t, v in city.items()],
            "thresholds": _thresholds(),
        },
    )
