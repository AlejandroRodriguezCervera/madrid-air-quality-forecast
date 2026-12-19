# Madrid NO₂ day-ahead forecast · end-to-end MLOps

[![CI](https://github.com/AlejandroRodriguezCervera/madrid-air-quality-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/AlejandroRodriguezCervera/madrid-air-quality-forecast/actions/workflows/ci.yml)
[![Nightly forecast](https://github.com/AlejandroRodriguezCervera/madrid-air-quality-forecast/actions/workflows/forecast.yml/badge.svg)](https://github.com/AlejandroRodriguezCervera/madrid-air-quality-forecast/actions/workflows/forecast.yml)
[![Weekly retrain](https://github.com/AlejandroRodriguezCervera/madrid-air-quality-forecast/actions/workflows/retrain.yml/badge.svg)](https://github.com/AlejandroRodriguezCervera/madrid-air-quality-forecast/actions/workflows/retrain.yml)

**Every night this repository forecasts hourly nitrogen dioxide (NO₂) for tomorrow at every
station of Madrid's air-quality network, publishes the forecast to a
[live dashboard](https://alejandrorodriguezcervera.github.io/madrid-air-quality-forecast/), scores
yesterday's forecast against what was actually measured, and retrains itself every week behind
a quality gate.** Everything runs on free, public data and GitHub Actions: no servers, no keys.

| | |
|---|---|
| **Task** | Hourly NO₂ for the 24 h of tomorrow, 23 stations, issued at 23:00 with 80 % intervals |
| **Data** | 1.6 M hourly NO₂ readings 2019–2026 ([datos.madrid.es](https://datos.madrid.es)) + hourly weather ([Open-Meteo](https://open-meteo.com), ECMWF IFS) |
| **Model** | One global LightGBM (point) + two quantile LightGBMs (P10 / P90) |
| **Holdout (all of 2026)** | **MAE 7.0 µg/m³**, 34 % lower error than the best naive baseline, R² 0.69 |
| **MLOps** | MLflow tracking · data validation · champion/challenger gate · CI · scheduled forecast & retrain · online monitoring · FastAPI + Docker |

<p align="center"><img src="reports/example_week.png" width="850" alt="Forecast vs observed NO2 for one week at Escuelas Aguirre"></p>

## Why this problem

NO₂ is Madrid's main traffic-related pollutant and the one behind the city's low-emission zone
and its "Protocolo de NO₂" traffic restrictions. A reliable next-day forecast at station level
is what lets a city (or a person with asthma, or a logistics company) act *before* an episode,
not after. The interesting part is that it is a genuinely hard forecasting problem: emissions
follow the traffic calendar, but concentrations are driven by how well the atmosphere disperses
them (wind, boundary-layer height, winter inversions).

## Results

Holdout = every forecast issued from 1 January 2026 onwards (≈190 k station-hours), never seen
during training or early stopping. Baselines use only information available at issue time.

| Model | MAE (µg/m³) | Model error vs. this |
|---|---:|---:|
| **LightGBM (this repo)** | **7.0** | |
| 7-day mean of the same hour | 10.6 | −34 % |
| Persistence (same hour today) | 10.9 | −36 % |
| Seasonal naive (same hour last week) | 13.7 | −49 % |

<p align="center"><img src="reports/mae_by_horizon.png" width="700" alt="MAE by forecast horizon"></p>

* The gain is largest at the morning (08–10 h) and evening (20–24 h) rush-hour peaks, which is
  exactly where persistence fails: the model knows *tomorrow's* calendar and weather.
* The 80 % interval covers 73 % of observations (slightly under-dispersed on extreme
  winter episodes, see limitations).
* Top drivers: horizon/hour, wind speed, boundary-layer height, last week's level and
  weekend/holiday. Full tables: [`reports/`](reports).

## Architecture

```mermaid
flowchart LR
  subgraph Sources
    A[datos.madrid.es<br/>validated hourly, 2019→]
    B[Real-time API<br/>last 30 days]
    C[Open-Meteo<br/>ECMWF IFS archive + forecast]
  end
  A & B --> I[ingest + validate]
  C --> I
  I --> F[features<br/>day-cube, leakage-safe]
  F --> T[train + backtest<br/>LightGBM ×3]
  T -->|params, metrics,<br/>tables| M[(MLflow)]
  T --> G{quality gate}
  G -->|pass| CH[models/champion]
  G -->|fail| CA[models/candidate]
  CH --> P[nightly forecast]
  P --> J[forecasts/latest.json]
  J --> D[GitHub Pages dashboard]
  J --> API[FastAPI · Docker]
  J --> MO[monitoring<br/>score vs observations]
  MO --> D
```

| Workflow | Schedule | What it does |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | every push / PR | ruff, pytest (offline, synthetic data), Docker build + API smoke test |
| [`forecast.yml`](.github/workflows/forecast.yml) | daily 00:20 UTC | pulls the last 30 days + weather forecast, validates, forecasts tomorrow, scores past forecasts, commits to the dashboard |
| [`retrain.yml`](.github/workflows/retrain.yml) | Mondays 03:00 UTC | full re-ingest, retrain, evaluate on the last 4 weeks, promote only if the gate passes, MLflow runs uploaded as artifacts |

## Design decisions worth reading

**1. One leakage-safe code path for training and serving.** Features are built on a
`(days × 24 h × stations)` numpy cube. Training uses every day since 2019 (1.6 M rows in ~3 s);
production calls the *same* function for one issue day. A test asserts both give identical
rows, and another checks every lag against the raw series so nothing after 23:00 leaks in.

**2. Predict the log-ratio to last week's level, not raw µg/m³.** NO₂ in Madrid falls every
year (the 2026 mean is ~35 % below 2019). A tree model trained on raw values cannot extrapolate
below what it has seen and was biased upwards on the holdout. Learning
`log1p(y) − log1p(mean of the last 7 days)` makes the model scale-free across stations and
robust to that trend (holdout MAE −7 %, bias more than halved). Quantiles survive monotone transforms, so the
interval models use the same target.

**3. Pin the weather model.** Open-Meteo's archive silently changes the underlying source over
time ("best match"): mean wind speed over Madrid dropped from ~10.6 to ~8 km/h from 2025 on,
purely an artefact. The model learnt "low wind ⇒ high NO₂" and over-forecast 2025–26.
History and forecasts now both come from ECMWF IFS, so the model sees the same weather
distribution in training and in production.

**4. A quality gate instead of "latest model wins".** A weekly retrain is only promoted if it
beats the best naive baseline by ≥ 5 %, its 80 % interval covers 70–90 % of the holdout, and
it is not more than 10 % worse than the current champion. Otherwise it is stored as
`models/candidate` and the job summary says why.

**5. Online monitoring, not just offline metrics.** Each published forecast is archived in
[`forecasts/history/`](forecasts/history) and scored once the day has been measured. The
dashboard shows rolling MAE, skill vs persistence and interval coverage; skill below zero for a
week raises an alert flag.

## API

```bash
make docker            # or: uvicorn aqf.api:app
curl localhost:8000/forecast/8      # Escuelas Aguirre, next 24 h with P10/P90
curl localhost:8000/model           # holdout metrics + gate report of the served model
```

| Endpoint | Returns |
|---|---|
| `GET /health` | status and served model id |
| `GET /model` | model card: training date, holdout metrics, gate report |
| `GET /forecast` · `GET /forecast/{station}` | latest published day-ahead forecast |
| `POST /predict` | scores arbitrary feature rows (batch / what-if) |

## Run it locally

```bash
git clone https://github.com/AlejandroRodriguezCervera/madrid-air-quality-forecast
cd madrid-air-quality-forecast
pip install -e ".[dev]"

aqf ingest      # ~40 MB of open data -> data/processed
aqf features    # training table
aqf train --test-start 2026-01-01   # train + evaluate + MLflow + gate
aqf forecast && aqf monitor
make mlflow-ui  # browse runs at http://localhost:5000
pytest -q       # 9 tests, offline
```

```
src/aqf/
  ingest.py     CKAN discovery, download, wide -> long parsing of Madrid's format
  weather.py    Open-Meteo archive + forecast (pinned model, retries)
  validate.py   schema, ranges, duplicates, freshness, station coverage
  features.py   vectorised day-cube features (lags, calendar, holidays, weather)
  train.py      split, LightGBM ×3, MLflow, registry, quality gate
  evaluate.py   metrics, baselines, breakdowns
  predict.py    nightly forecast -> JSON
  monitor.py    scores archived forecasts against observations
  api.py        FastAPI service
docs/           static dashboard (GitHub Pages)
```

## Limitations and next steps

* Training uses *observed* (analysis) weather for the target day while production uses the
  ECMWF forecast, so live errors will be somewhat higher than the holdout; the monitoring page
  measures exactly that gap.
* Real-time values are provisional until the city validates them.
* Extreme winter episodes are under-predicted (peaks > 150 µg/m³ are rare in recent years);
  the hourly 200 µg/m³ limit was not exceeded once in the 2026 holdout, so exceedance
  classification is not evaluated.
* Next: hyper-parameter search tracked in MLflow, conformal calibration of the intervals,
  PM2.5 / O₃ targets, and using traffic-intensity open data as features.

## Data and licence

Air-quality data: © Ayuntamiento de Madrid, [Portal de Datos Abiertos](https://datos.madrid.es)
(open licence with attribution). Weather: [Open-Meteo](https://open-meteo.com) (CC BY 4.0),
ECMWF IFS. Code under the [MIT licence](LICENSE).
