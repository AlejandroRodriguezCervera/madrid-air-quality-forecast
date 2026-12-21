"""Score past forecasts against what was actually measured (online performance monitoring).

For every archived forecast whose target day is now observed, compute MAE, interval coverage
and the skill against persistence. Results go to ``reports/monitoring.csv`` and a JSON summary
the dashboard displays. A sustained drop in skill is the signal to investigate / retrain.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from . import config
from .predict import FORECAST_DIR

log = logging.getLogger(__name__)


def score_history(measurements: pd.DataFrame) -> pd.DataFrame:
    no2 = measurements[measurements["pollutant"] == config.TARGET]
    obs = no2.set_index(["station", "timestamp"])["value"]
    rows = []
    for path in sorted((FORECAST_DIR / "history").glob("*.json")):
        fc = json.loads(path.read_text(encoding="utf-8"))
        recs = []
        for st in fc["stations"]:
            for h in st["hours"]:
                t = pd.Timestamp(h["time"])
                y = obs.get((st["station"], t), np.nan)
                y_pers = obs.get((st["station"], t - pd.Timedelta(days=1)), np.nan)
                recs.append((y, h["no2"], h["low"], h["high"], y_pers))
        a = np.array(recs, dtype=float)
        mask = ~np.isnan(a[:, 0])
        if mask.sum() < 0.5 * len(a):
            continue  # target day not observed yet
        a = a[mask]
        pers_mask = ~np.isnan(a[:, 4])
        mae = np.abs(a[:, 1] - a[:, 0]).mean()
        mae_p = np.abs(a[pers_mask, 4] - a[pers_mask, 0]).mean()
        rows.append(
            {
                "target_date": fc["target_date"],
                "model_run_id": fc["model_run_id"][:8],
                "mae": round(mae, 2),
                "persistence_mae": round(mae_p, 2),
                "skill_vs_persistence": round(1 - mae / mae_p, 3),
                "coverage_80": round(((a[:, 0] >= a[:, 2]) & (a[:, 0] <= a[:, 3])).mean(), 3),
                "n": int(len(a)),
            }
        )
    return pd.DataFrame(rows)


def run(measurements: pd.DataFrame, alert_window: int = 14, alert_skill: float = 0.0) -> dict:
    df = score_history(measurements)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.REPORTS_DIR / "monitoring.csv", index=False)
    summary = {"days_scored": int(len(df))}
    if len(df):
        recent = df.tail(alert_window)
        summary |= {
            "recent_mae": round(float(recent["mae"].mean()), 2),
            "recent_persistence_mae": round(float(recent["persistence_mae"].mean()), 2),
            "recent_coverage_80": round(float(recent["coverage_80"].mean()), 3),
        }
        skill = 1 - summary["recent_mae"] / summary["recent_persistence_mae"]
        summary["recent_skill_vs_persistence"] = round(skill, 3)
        summary["alert"] = bool(len(recent) >= 7 and skill < alert_skill)
        summary["daily"] = df.tail(60).to_dict(orient="records")
    site = config.SITE_DIR / "data"
    site.mkdir(parents=True, exist_ok=True)
    (site / "monitoring.json").write_text(json.dumps(summary, indent=1))
    from .dashboard import export_recent

    export_recent(measurements, FORECAST_DIR)
    return summary
