.PHONY: install test lint ingest train forecast serve docker

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests && ruff format --check src tests

ingest:
	aqf ingest && aqf features

train:
	aqf train

forecast:
	aqf forecast && aqf monitor

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db

serve:
	uvicorn aqf.api:app --reload

docker:
	docker build -t madrid-aq-forecast . && docker run --rm -p 8000:8000 madrid-aq-forecast
