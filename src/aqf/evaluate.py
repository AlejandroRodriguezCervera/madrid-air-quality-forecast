"""Metrics and baselines shared by training, promotion and monitoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

# Naive forecasts every model must beat. All use only information available at issue time.
BASELINES = {
    "persistence_24h": "same_hour_today",  # tomorrow at hour k == today at hour k
    "seasonal_naive_7d": "same_hour_last_week",  # same hour, same weekday last week
    "mean_same_hour_7d": "same_hour_mean_7d",  # average of the same hour over the last week
}


def point_metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    mask = ~(np.isnan(y) | np.isnan(yhat))
    y, yhat = y[mask], yhat[mask]
    err = yhat - y
    ss_res, ss_tot = float((err**2).sum()), float(((y - y.mean()) ** 2).sum())
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "bias": float(err.mean()),
        "r2": 1 - ss_res / ss_tot if ss_tot else float("nan"),
        "n": int(mask.sum()),
    }


def interval_metrics(y, lo, hi) -> dict[str, float]:
    return {
        "coverage_80": float(((y >= lo) & (y <= hi)).mean()),
        "mean_width_80": float((hi - lo).mean()),
    }


def exceedance_metrics(y, yhat, threshold: float = config.EU_HOURLY_LIMIT) -> dict[str, float]:
    obs, pred = y > threshold, yhat > threshold
    tp = int((obs & pred).sum())
    return {
        "exceed_observed": int(obs.sum()),
        "exceed_predicted": int(pred.sum()),
        "exceed_hits": tp,
    }


def evaluate_frame(df: pd.DataFrame, pred_col: str = "pred") -> dict[str, float]:
    """Model metrics plus skill score against every baseline on the same rows."""
    y = df["target"].to_numpy()
    out = {f"model_{k}": v for k, v in point_metrics(y, df[pred_col].to_numpy()).items()}
    for name, col in BASELINES.items():
        m = point_metrics(y, df[col].to_numpy())
        out[f"{name}_mae"] = m["mae"]
        out[f"skill_vs_{name}"] = 1 - out["model_mae"] / m["mae"]
    if {"q10", "q90"} <= set(df.columns):
        out |= interval_metrics(y, df["q10"].to_numpy(), df["q90"].to_numpy())
    out |= exceedance_metrics(y, df[pred_col].to_numpy())
    return out


def breakdown(df: pd.DataFrame, by: str, pred_col: str = "pred") -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by):
        y = g["target"].to_numpy()
        rows.append(
            {
                by: key,
                "model_mae": point_metrics(y, g[pred_col].to_numpy())["mae"],
                **{
                    f"{b}_mae": point_metrics(y, g[c].to_numpy())["mae"]
                    for b, c in BASELINES.items()
                },
                "n": len(g),
            }
        )
    return pd.DataFrame(rows)
