import pandas as pd
import pytest
from fastapi.testclient import TestClient

from aqf import config, features, predict, train


@pytest.fixture()
def trained(synthetic, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "SITE_DIR", tmp_path / "site")
    monkeypatch.setattr(config, "MLFLOW_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(predict, "FORECAST_DIR", tmp_path / "forecasts")
    monkeypatch.setattr(train, "PARAMS", train.PARAMS | {"num_leaves": 15, "min_data_in_leaf": 20})
    meas, w = synthetic
    ds = features.build_dataset(meas, w)
    gate = train.Gate(min_skill_vs_best_baseline=-1.0, coverage_range=(0.0, 1.0))
    res = train.run(ds, test_days=14, valid_days=21, gate=gate)
    return res, meas, w, tmp_path


def test_training_promotes_and_beats_baseline(trained):
    res, *_ = trained
    assert res.promoted
    assert res.metrics["model_mae"] < res.metrics["seasonal_naive_7d_mae"]
    assert (config.MODELS_DIR / "champion" / "pred.txt.gz").exists()


def test_forecast_and_api(trained, monkeypatch):
    res, meas, w, tmp = trained
    fc = predict.make_forecast(meas, w)
    predict.save_forecast(fc)
    assert len(fc["stations"]) == 3 and len(fc["stations"][0]["hours"]) == 24
    h = fc["stations"][0]["hours"][0]
    assert h["low"] <= h["no2"] <= h["high"]

    from aqf import api

    monkeypatch.setattr(api, "FORECAST_DIR", tmp / "forecasts")
    api._model.cache_clear()
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/forecast/8").json()["station"] == 8
    assert client.get("/forecast/999").status_code == 404
    row = features.build_dataset(meas, w).iloc[[0]][features.FEATURES]
    r = client.post("/predict", json={"rows": row.astype(float).to_dict("records")})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 1


def test_gate_blocks_bad_candidate():
    metrics = {
        "model_mae": 12.0,
        "persistence_24h_mae": 10.0,
        "seasonal_naive_7d_mae": 11.0,
        "mean_same_hour_7d_mae": 10.5,
        "coverage_80": 0.8,
    }
    report = train.check_gate(metrics, train.Gate(), None)
    assert not report["passed"]
    assert not report["checks"]["beats_best_baseline"]


def test_latest_complete_day(synthetic):
    meas, _ = synthetic
    assert predict.latest_complete_day(meas) == pd.Timestamp("2024-04-30")
