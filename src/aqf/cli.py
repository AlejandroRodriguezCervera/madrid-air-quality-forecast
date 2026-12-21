"""Command-line entry point: ``aqf <command>``.

aqf ingest     download air quality, stations and weather -> data/processed
aqf features   build the training table
aqf train      train + evaluate + log to MLflow + promotion gate
aqf forecast   publish tonight's day-ahead forecast with the champion
aqf monitor    score past forecasts against observations
aqf all        ingest -> features -> train -> forecast -> monitor
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date

import pandas as pd

from . import config, features, ingest, monitor, predict, train, weather

log = logging.getLogger("aqf")


def _paths():
    p = config.PROCESSED_DIR
    return p / "measurements.parquet", p / "weather.parquet", p / "dataset.parquet"


def cmd_ingest(args) -> None:
    rt = ingest.download_realtime_last30()
    if args.recent:
        # nightly forecasting only needs the last week of pollution + the weather forecast
        _ingest_recent(rt)
        return
    hist = ingest.download_history(first_year=args.first_year)
    meas = ingest.combine(hist, rt)
    from .validate import validate_measurements

    report = validate_measurements(meas)
    log.info("validation: %s", json.dumps(report))
    ingest.save_processed(meas)
    ingest.download_stations().to_csv(config.DATA_DIR / "stations.csv", index=False)
    end = meas["timestamp"].max().date()
    wx = weather.build_weather(date(args.first_year, 1, 1), end, with_forecast=True)
    wx.to_parquet(_paths()[1], index=False)
    log.info(
        "measurements %s rows until %s; weather until %s", len(meas), end, wx["timestamp"].max()
    )


def _ingest_recent(rt: pd.DataFrame) -> None:
    from .validate import validate_measurements

    log.info("validation: %s", json.dumps(validate_measurements(rt)))
    ingest.save_processed(rt)
    stations_csv = config.DATA_DIR / "stations.csv"
    if not stations_csv.exists():
        ingest.download_stations().to_csv(stations_csv, index=False)
    weather.fetch_forecast(past_days=31, forecast_days=2).to_parquet(_paths()[1], index=False)
    log.info("recent ingest: %s rows until %s", len(rt), rt["timestamp"].max())


def cmd_features(args) -> None:
    m, w, d = _paths()
    ds = features.build_dataset(pd.read_parquet(m), pd.read_parquet(w))
    ds.to_parquet(d, index=False)
    log.info("dataset: %s rows, %s..%s", len(ds), ds["issue_date"].min(), ds["issue_date"].max())


def cmd_train(args) -> None:
    ds = pd.read_parquet(_paths()[2])
    res = train.run(
        ds, test_start=args.test_start, test_days=args.test_days, promote=not args.no_promote
    )
    log.info(
        "run %s | MAE %.2f | gate %s | promoted %s",
        res.run_id[:8],
        res.metrics["model_mae"],
        res.gate_report["checks"],
        res.promoted,
    )


def cmd_forecast(args) -> None:
    m, w, _ = _paths()
    meas, wx = pd.read_parquet(m), pd.read_parquet(w)
    stations_csv = config.DATA_DIR / "stations.csv"
    stations = pd.read_csv(stations_csv) if stations_csv.exists() else None
    issue = pd.Timestamp(args.issue_date) if args.issue_date else None
    if stations is not None:
        from .dashboard import export_stations

        export_stations(stations)
    fc = predict.make_forecast(meas, wx, stations, issue)
    predict.save_forecast(fc)
    log.info("forecast for %s published (%d stations)", fc["target_date"], len(fc["stations"]))


def cmd_monitor(args) -> None:
    summary = monitor.run(pd.read_parquet(_paths()[0]))
    log.info("monitoring: %s", {k: v for k, v in summary.items() if k != "daily"})


def cmd_all(args) -> None:
    for fn in (cmd_ingest, cmd_features, cmd_train, cmd_forecast, cmd_monitor):
        fn(args)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    p = argparse.ArgumentParser(
        prog="aqf", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--first-year", type=int, default=config.FIRST_YEAR)
    p.add_argument("--test-start", default=None, help="holdout start date (default: last N days)")
    p.add_argument("--test-days", type=int, default=28)
    p.add_argument("--no-promote", action="store_true")
    p.add_argument("--issue-date", default=None)
    p.add_argument("--recent", action="store_true", help="ingest only the last 30 days")
    p.add_argument("command", choices=["ingest", "features", "train", "forecast", "monitor", "all"])
    args = p.parse_args(argv)
    globals()[f"cmd_{args.command}"](args)


if __name__ == "__main__":
    main()
