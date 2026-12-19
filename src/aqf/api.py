"""FastAPI service that serves the champion model's forecasts.

Endpoints
---------
GET /health               liveness + which model is loaded
GET /model                model card: metrics on the holdout, gate report, training date
GET /forecast             latest published day-ahead forecast (all stations)
GET /forecast/{station}   latest forecast for one station
POST /predict             on-demand scoring of feature rows (for batch / what-if use)
"""

from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__, config
from .features import FEATURES
from .predict import FORECAST_DIR
from .train import load_models, predict

app = FastAPI(
    title="Madrid NO2 day-ahead forecast",
    version=__version__,
    description="Hourly NO2 forecasts for the 24 stations of Madrid's air-quality network.",
)


@lru_cache(maxsize=1)
def _model():
    return load_models(config.MODELS_DIR / "champion")


def _latest() -> dict:
    path = FORECAST_DIR / "latest.json"
    if not path.exists():
        raise HTTPException(503, "no forecast has been published yet")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    try:
        _, meta = _model()
    except FileNotFoundError:
        return {"status": "degraded", "model": None}
    return {"status": "ok", "model_run_id": meta["run_id"], "trained_at": meta["trained_at"]}


@app.get("/model")
def model_card() -> dict:
    _, meta = _model()
    keys = ["run_id", "trained_at", "data_until", "test_start", "metrics", "gate_report"]
    return {k: meta.get(k) for k in keys}


@app.get("/forecast")
def forecast() -> dict:
    return _latest()


@app.get("/forecast/{station}")
def forecast_station(station: int) -> dict:
    fc = _latest()
    for st in fc["stations"]:
        if st["station"] == station:
            return {k: v for k, v in fc.items() if k != "stations"} | st
    raise HTTPException(404, f"unknown station {station}")


class Rows(BaseModel):
    rows: list[dict] = Field(..., description=f"Feature rows with keys {FEATURES}")


@app.post("/predict")
def predict_rows(payload: Rows) -> dict:
    df = pd.DataFrame(payload.rows)
    missing = sorted(set(FEATURES) - set(df.columns))
    if missing:
        raise HTTPException(422, f"missing features: {missing}")
    models, meta = _model()
    scored = predict(models, df[FEATURES].astype(float).astype({"station": "int16"}))
    cols = ["pred", "q10", "q90"]
    return {"model_run_id": meta["run_id"], "predictions": scored[cols].round(2).to_dict("records")}
