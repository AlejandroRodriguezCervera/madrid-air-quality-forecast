"""Train, evaluate, track and (conditionally) promote the forecasting model.

Pipeline
--------
1. Time-based split on the issue date: ``train | valid (early stopping) | test (holdout)``.
2. Fit three LightGBM models: the median-ish point forecast (L2) plus the 10th and 90th
   percentiles, which give an 80 % prediction interval.
3. Evaluate on the holdout against naive baselines, log everything to MLflow.
4. Refit on *all* data with the early-stopped number of trees -> candidate model.
5. Promotion gate: the candidate replaces the champion only if it passes quality checks.
"""

from __future__ import annotations

import gzip
import json
import logging
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config, evaluate
from .features import CATEGORICAL, FEATURES

log = logging.getLogger(__name__)

PARAMS = {
    "learning_rate": 0.08,
    "num_leaves": 127,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "num_threads": 0,
    "seed": 42,
}
QUANTILES = {"q10": 0.1, "q90": 0.9}


# The model learns the log-ratio between the target and the station's level over the last
# week. This makes it scale-free across stations and robust to slow trends (NO2 in Madrid
# falls every year), which a raw-target model extrapolates badly. Quantiles are preserved by
# monotone transforms, so the interval models use the same target.
def to_target(df: pd.DataFrame) -> pd.Series:
    return np.log1p(df["target"]) - np.log1p(df["mean_last_7d"])


def from_target(df: pd.DataFrame, raw: np.ndarray) -> np.ndarray:
    return np.expm1(raw + np.log1p(df["mean_last_7d"].to_numpy()))


@dataclass
class Gate:
    """Quality checks a candidate must pass before it serves predictions."""

    min_skill_vs_best_baseline: float = 0.05
    coverage_range: tuple[float, float] = (0.70, 0.90)
    max_regression_vs_champion: float = 0.10  # guardrail against a silently broken training run


@dataclass
class TrainResult:
    run_id: str
    trained_at: str
    data_until: str
    test_start: str
    metrics: dict
    best_iterations: dict
    promoted: bool = False
    gate_report: dict = field(default_factory=dict)


def split(df: pd.DataFrame, test_start: pd.Timestamp, valid_days: int = 120):
    """Chronological split on issue date: train | valid (early stopping) | test (holdout)."""
    valid_start = test_start - pd.Timedelta(days=valid_days)
    train = df[df["issue_date"] < valid_start]
    valid = df[(df["issue_date"] >= valid_start) & (df["issue_date"] < test_start)]
    test = df[df["issue_date"] >= test_start]
    return train, valid, test


def _dataset(df: pd.DataFrame, reference=None) -> lgb.Dataset:
    return lgb.Dataset(
        df[FEATURES],
        to_target(df),
        categorical_feature=CATEGORICAL,
        reference=reference,
        free_raw_data=False,
    )


def fit_models(train: pd.DataFrame, valid: pd.DataFrame, max_rounds: int = 2000):
    dtrain, dvalid = _dataset(train), None
    dvalid = _dataset(valid, reference=dtrain)
    models, best = {}, {}
    objectives = {"pred": {"objective": "regression", "metric": "l1"}} | {
        k: {"objective": "quantile", "alpha": a, "metric": "quantile"} for k, a in QUANTILES.items()
    }
    for name, obj in objectives.items():
        booster = lgb.train(
            PARAMS | obj,
            dtrain,
            num_boost_round=max_rounds,
            valid_sets=[dvalid],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )
        models[name], best[name] = booster, booster.best_iteration
        log.info("%s: best iteration %d", name, booster.best_iteration)
    return models, best


def refit_all(df: pd.DataFrame, best: dict) -> dict:
    data = _dataset(df)
    objectives = {"pred": {"objective": "regression"}} | {
        k: {"objective": "quantile", "alpha": a} for k, a in QUANTILES.items()
    }
    return {
        name: lgb.train(PARAMS | obj, data, num_boost_round=max(50, int(best[name] * 1.1)))
        for name, obj in objectives.items()
    }


def predict(models: dict, df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for name, booster in models.items():
        out[name] = np.clip(from_target(df, booster.predict(df[FEATURES])), 0, None)
    # quantile models are trained independently; enforce q10 <= pred <= q90
    if {"q10", "q90"} <= set(out.columns):
        lo = np.minimum(out["q10"], out["pred"])
        hi = np.maximum(out["q90"], out["pred"])
        out["q10"], out["q90"] = lo, hi
    return out


# ------------------------------------------------------------------------------------------
# Model registry (a folder per model, champion = what the API serves)
# ------------------------------------------------------------------------------------------
def save_models(models: dict, meta: dict, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for name, booster in models.items():
        with gzip.open(path / f"{name}.txt.gz", "wt") as fh:
            fh.write(booster.model_to_string())
    (path / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))


def load_models(path: Path | None = None) -> tuple[dict, dict]:
    path = path or config.MODELS_DIR / "champion"
    models = {}
    for f in sorted(path.glob("*.txt.gz")):
        with gzip.open(f, "rt") as fh:
            models[f.name.split(".")[0]] = lgb.Booster(model_str=fh.read())
    meta = json.loads((path / "metadata.json").read_text())
    return models, meta


def check_gate(metrics: dict, gate: Gate, champion_meta: dict | None) -> dict:
    best_baseline = min(metrics[f"{b}_mae"] for b in evaluate.BASELINES)
    skill = 1 - metrics["model_mae"] / best_baseline
    checks = {
        "beats_best_baseline": skill >= gate.min_skill_vs_best_baseline,
        "interval_coverage_ok": gate.coverage_range[0]
        <= metrics.get("coverage_80", 0.8)
        <= gate.coverage_range[1],
    }
    if champion_meta:
        champ_mae = champion_meta["metrics"]["model_mae"]
        checks["no_regression_vs_champion"] = metrics["model_mae"] <= champ_mae * (
            1 + gate.max_regression_vs_champion
        )
    return {"skill_vs_best_baseline": skill, "checks": checks, "passed": all(checks.values())}


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# ------------------------------------------------------------------------------------------
def run(
    dataset: pd.DataFrame,
    test_start: str | None = None,
    test_days: int = 28,
    valid_days: int = 120,
    promote: bool = True,
    experiment: str = "madrid-no2-day-ahead",
    gate: Gate | None = None,
) -> TrainResult:
    import mlflow

    gate = gate or Gate()
    last = dataset["issue_date"].max()
    ts = pd.Timestamp(test_start) if test_start else last - pd.Timedelta(days=test_days - 1)
    train, valid, test = split(dataset, ts, valid_days)
    log.info("train %d | valid %d | test %d rows", len(train), len(valid), len(test))

    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(experiment)
    with mlflow.start_run() as run_:
        mlflow.log_params(
            PARAMS | {"features": len(FEATURES), "test_start": ts.date(), "target": "log_ratio_7d"}
        )
        mlflow.set_tags({"git_sha": _git_sha(), "data_until": str(last.date())})

        models, best = fit_models(train, valid)
        scored = predict(models, test)
        metrics = evaluate.evaluate_frame(scored)
        mlflow.log_metrics({k: v for k, v in metrics.items() if np.isfinite(v)})
        mlflow.log_params({f"best_iter_{k}": v for k, v in best.items()})

        by_h = evaluate.breakdown(scored, "horizon")
        by_s = evaluate.breakdown(scored, "station")
        imp = pd.DataFrame(
            {"feature": FEATURES, "gain": models["pred"].feature_importance("gain")}
        ).sort_values("gain", ascending=False)
        for name, frame in {"by_horizon": by_h, "by_station": by_s, "importance": imp}.items():
            mlflow.log_table(frame, f"{name}.json")

        final = refit_all(dataset, best)
        champion_dir = config.MODELS_DIR / "champion"
        champion_meta = None
        if (champion_dir / "metadata.json").exists():
            champion_meta = json.loads((champion_dir / "metadata.json").read_text())
        gate_report = check_gate(metrics, gate, champion_meta)
        mlflow.log_dict(gate_report, "gate_report.json")
        mlflow.set_tag("promoted", gate_report["passed"] and promote)

        result = TrainResult(
            run_id=run_.info.run_id,
            trained_at=datetime.now(UTC).isoformat(timespec="seconds"),
            data_until=str(last.date() + pd.Timedelta(days=1)),
            test_start=str(ts.date()),
            metrics=metrics,
            best_iterations=best,
            gate_report=gate_report,
        )
        meta = asdict(result) | {"features": FEATURES, "gate": asdict(gate)}
        candidate_dir = config.MODELS_DIR / "candidate"
        save_models(final, meta, candidate_dir)

        if promote and gate_report["passed"]:
            if champion_dir.exists():
                archive = config.MODELS_DIR / "archive" / champion_meta["run_id"][:8]
                archive.parent.mkdir(parents=True, exist_ok=True)
                shutil.rmtree(archive, ignore_errors=True)
                shutil.move(champion_dir, archive)
            result.promoted = True
            meta["promoted"] = True
            save_models(final, meta, champion_dir)
            shutil.rmtree(candidate_dir)
        _write_report(result, scored, by_h, by_s, imp)
        try:
            from .dashboard import export_model

            export_model(scored, by_h, by_s, imp, asdict(result), dataset)
        except Exception as exc:  # noqa: BLE001 - the dashboard must never fail training
            log.warning("could not export dashboard data: %s", exc)
    return result


def _write_report(result: TrainResult, scored, by_h, by_s, imp) -> None:
    out = config.REPORTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "latest_training.json").write_text(json.dumps(asdict(result), indent=2, default=str))
    by_h.round(3).to_csv(out / "mae_by_horizon.csv", index=False)
    by_s.round(3).to_csv(out / "mae_by_station.csv", index=False)
    imp.round(1).to_csv(out / "feature_importance.csv", index=False)
    try:
        from .plots import training_figures

        training_figures(scored, by_h, by_s, imp, out)
    except Exception as exc:  # noqa: BLE001 - plots must never fail a training run
        log.warning("could not draw figures: %s", exc)
