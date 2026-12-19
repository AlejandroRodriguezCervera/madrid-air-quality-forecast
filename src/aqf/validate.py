"""Lightweight data-quality checks run on every ingestion (fail fast, before training)."""

from __future__ import annotations

import pandas as pd

from . import config


class DataValidationError(RuntimeError):
    pass


def validate_measurements(df: pd.DataFrame, max_staleness_days: int = 3) -> dict:
    """Schema, value ranges, duplicates, freshness and station coverage."""
    errors: list[str] = []
    expected = {"station", "pollutant", "timestamp", "value"}
    if missing := expected - set(df.columns):
        raise DataValidationError(f"missing columns: {sorted(missing)}")

    no2 = df[df["pollutant"] == config.TARGET]
    if no2.empty:
        raise DataValidationError("no NO2 data")
    if (df["value"] < 0).any():
        errors.append("negative concentrations")
    if (no2["value"] > 1000).any():
        errors.append("implausible NO2 > 1000 µg/m3")
    dups = df.duplicated(["station", "pollutant", "timestamp"]).sum()
    if dups:
        errors.append(f"{dups} duplicated keys")

    last = no2["timestamp"].max()
    staleness = (pd.Timestamp.now(tz=config.TIMEZONE).tz_localize(None) - last).days
    n_recent = no2.loc[no2["timestamp"] > last - pd.Timedelta(days=1), "station"].nunique()
    n_total = no2["station"].nunique()
    if staleness > max_staleness_days:
        errors.append(f"NO2 data is {staleness} days old")
    if n_recent < 0.75 * n_total:
        errors.append(f"only {n_recent}/{n_total} stations reported in the last 24 h")

    report = {
        "rows": int(len(df)),
        "no2_rows": int(len(no2)),
        "stations": int(n_total),
        "last_timestamp": str(last),
        "stations_last_24h": int(n_recent),
        "errors": errors,
    }
    if errors:
        raise DataValidationError("; ".join(errors))
    return report
