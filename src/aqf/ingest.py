"""Download and normalise Madrid's air-quality data.

Madrid publishes hourly measurements in a *wide* layout: one row per station, pollutant and
day, with 24 value columns (``H01``..``H24``) and 24 validity flags (``V01``..``V24``).
The same layout is used by the yearly validated files and by the real-time API, so a single
parser turns all of them into a tidy ``(station, pollutant, timestamp, value)`` table.

Hour ``Hnn`` is the average of the hour that *ends* at ``nn:00`` local time, so ``H01`` is
stamped ``00:00`` (start of the interval) to keep a regular 0..23 hourly index.
"""

from __future__ import annotations

import io
import logging
import re
import zipfile
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import requests

from . import config

log = logging.getLogger(__name__)
HOURS = [f"{h:02d}" for h in range(1, 25)]
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "madrid-aq-forecast/0.1 (open-source research project)"


# ------------------------------------------------------------------------------------------
# Parsing
# ------------------------------------------------------------------------------------------
def parse_wide(df: pd.DataFrame, pollutants: Iterable[int] | None = None) -> pd.DataFrame:
    """Convert Madrid's wide hourly layout to a tidy long table.

    Only values flagged ``V`` (valid) are kept; everything else becomes missing.
    """
    df = df.rename(columns=lambda c: c.strip().lstrip("\ufeff").upper())
    pollutants = list(pollutants or config.POLLUTANTS)
    df = df[df["MAGNITUD"].astype(int).isin(pollutants)]
    if df.empty:
        return _empty()

    keys = df[["ESTACION", "MAGNITUD", "ANO", "MES", "DIA"]].astype(int)
    values = (
        df[[f"H{h}" for h in HOURS]]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype="float64", copy=True)
    )
    flags = df[[f"V{h}" for h in HOURS]].astype(str).apply(lambda s: s.str.strip()).to_numpy()
    values[flags != "V"] = float("nan")

    long = pd.DataFrame(
        {
            "station": keys["ESTACION"].to_numpy().repeat(24),
            "magnitude": keys["MAGNITUD"].to_numpy().repeat(24),
            "date": pd.to_datetime(
                dict(year=keys["ANO"], month=keys["MES"], day=keys["DIA"]), errors="coerce"
            )
            .to_numpy()
            .repeat(24),
            "hour": list(range(24)) * len(df),
            "value": values.reshape(-1),
        }
    )
    long = long.dropna(subset=["date", "value"])
    long["timestamp"] = long["date"] + pd.to_timedelta(long["hour"], unit="h")
    long["pollutant"] = long["magnitude"].map(config.POLLUTANTS)
    return (
        long[["station", "pollutant", "timestamp", "value"]]
        .astype({"station": "int16", "value": "float32"})
        .reset_index(drop=True)
    )


def _empty() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station": pd.Series(dtype="int16"),
            "pollutant": pd.Series(dtype="object"),
            "timestamp": pd.Series(dtype="datetime64[ns]"),
            "value": pd.Series(dtype="float32"),
        }
    )


def read_wide_csv(raw: bytes | str | Path) -> pd.DataFrame:
    if isinstance(raw, bytes):
        raw = io.BytesIO(raw)
    return pd.read_csv(raw, sep=";", dtype=str, encoding="utf-8-sig")


def parse_zip(content: bytes) -> pd.DataFrame:
    """Parse a yearly zip. Older years ship one CSV per year, newer ones one per month."""
    frames = []
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        for name in zf.namelist():
            if name.lower().endswith(".csv"):
                frames.append(parse_wide(read_wide_csv(zf.read(name))))
    return pd.concat(frames, ignore_index=True) if frames else _empty()


# ------------------------------------------------------------------------------------------
# Downloading
# ------------------------------------------------------------------------------------------
def _get(url: str, timeout: int = 180) -> bytes:
    r = SESSION.get(url, timeout=timeout)
    r.raise_for_status()
    return r.content


def list_hourly_resources() -> dict[str, str]:
    """Return ``{period: url}`` for the hourly dataset using the portal's CKAN API.

    ``period`` is a year (``"2023"``) for the yearly zips or ``"current"`` for the rolling
    CSV that holds everything since the last closed year.
    """
    meta = requests.get(config.CKAN_API, params={"id": config.HOURLY_DATASET}, timeout=60)
    meta.raise_for_status()
    out: dict[str, str] = {}
    for res in meta.json()["result"]["resources"]:
        fmt, desc = (res.get("format") or "").upper(), res.get("description") or ""
        if fmt == "ZIP" and (m := re.search(r"(\d{4})\s*$", desc)):
            out[m.group(1)] = res["url"]
        elif fmt == "CSV" and "desde" in desc.lower().split(".")[-1]:
            out["current"] = res["url"]
    return out


def download_history(first_year: int = config.FIRST_YEAR, force: bool = False) -> pd.DataFrame:
    """Download validated hourly data from ``first_year`` until the latest published month."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    resources = list_hourly_resources()
    frames = []
    for period, url in sorted(resources.items()):
        if period != "current" and int(period) < first_year:
            continue
        cache = config.RAW_DIR / f"hourly_{period}.parquet"
        if cache.exists() and not force and period != "current":
            frames.append(pd.read_parquet(cache))
            continue
        log.info("downloading %s", period)
        content = _get(url)
        df = parse_zip(content) if period != "current" else parse_wide(read_wide_csv(content))
        df.to_parquet(cache, index=False)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def download_realtime_last30() -> pd.DataFrame:
    """Last ~30 days from the real-time API (not yet validated by the city)."""
    return parse_wide(read_wide_csv(_get(config.REALTIME_LAST30_CSV, timeout=60)))


def download_stations() -> pd.DataFrame:
    meta = requests.get(config.CKAN_API, params={"id": config.STATIONS_DATASET}, timeout=60)
    meta.raise_for_status()
    url = next(r["url"] for r in meta.json()["result"]["resources"] if r["format"] == "CSV")
    df = pd.read_csv(io.BytesIO(_get(url)), sep=";", encoding="utf-8-sig")
    df = df.rename(
        columns={
            "CODIGO_CORTO": "station",
            "ESTACION": "name",
            "NOM_TIPO": "type",
            "LONGITUD": "lon",
            "LATITUD": "lat",
            "ALTITUD": "altitude",
        }
    )
    df["measures_no2"] = df["NO2"].astype(str).str.upper().eq("X")
    return df[["station", "name", "type", "lat", "lon", "altitude", "measures_no2"]]


def combine(history: pd.DataFrame, realtime: pd.DataFrame | None) -> pd.DataFrame:
    """Merge validated history with real-time data; validated values win on overlap."""
    if realtime is None or realtime.empty:
        out = history
    else:
        out = pd.concat([history, realtime], ignore_index=True)
        out = out.drop_duplicates(["station", "pollutant", "timestamp"], keep="first")
    return out.sort_values(["pollutant", "station", "timestamp"]).reset_index(drop=True)


def save_processed(df: pd.DataFrame, name: str = "measurements") -> Path:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = config.PROCESSED_DIR / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path
