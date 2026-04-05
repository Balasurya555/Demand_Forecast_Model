.PHONY: install data features train train-all api dashboard mlflow-ui pipeline \
       test test-fast docker-up docker-down docker-logs docker-build \
       monitor simulate clean clean-data clean-models clean-all

install:
	pip install -r requirements.txt

data:
	python -m src.ingestion.loader

features:
	python -m src.features.pipeline

pipeline: data features

train:
	python -m src.models.train_all --models lgbm --val-days 28

train-all:
	python -m src.models.train_all --models lgbm prophet lstm ensemble --val-days 28

api:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	streamlit run src/dashboard/app.py --server.port 8501

mlflow-ui:
	mlflow ui --port 5000

test:
	pytest tests/ -v

test-fast:
	pytest tests/ -v -m "not slow"

docker-build:
	docker-compose build

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

docker-logs:
	docker-compose logs -f

monitor:
	python -m src.monitoring.drift

simulate:
	python -m src.ingestion.simulator

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

clean-data:
	rm -rf data/processed/*

clean-models:
	rm -rf models/*

clean-all: clean clean-data clean-models
