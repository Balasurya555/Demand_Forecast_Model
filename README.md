# Demand Analysis & Forecasting System

A production-grade demand forecasting platform built on the Kaggle **Store Sales – Time Series Forecasting** dataset (Corporación Favorita). It covers the full ML lifecycle: ingestion → feature engineering → multi-model training → REST API serving → Streamlit dashboard.

## Architecture

```
Data Sources  →  Feature Store  →  Models (Prophet / LightGBM / LSTM / Ensemble)
                                         ↓
                              MLflow Model Registry
                                         ↓
                         FastAPI Inference Service (/forecast)
                                         ↓
                    Streamlit Dashboard + Alerting + Reports
```

## Stack

| Layer | Tool |
|---|---|
| Data processing | Pandas, Polars |
| Models | Prophet, LightGBM, PyTorch (LSTM) |
| Experiment tracking | MLflow |
| API | FastAPI + Uvicorn |
| Dashboard | Streamlit |
| Monitoring | Evidently AI |
| Containers | Docker + docker-compose |
| Testing | pytest + Great Expectations |

## Quick Start

```bash
# 1. Clone and install
pip install -r requirements.txt

# 2. Download Kaggle dataset
kaggle competitions download -c store-sales-time-series-forecasting
unzip store-sales-time-series-forecasting.zip -d data/raw/

# 3. Run full pipeline
python src/ingestion/loader.py
python src/features/pipeline.py
python src/models/train_all.py

# 4. Start services
docker-compose up -d

# 5. Open dashboard
streamlit run src/dashboard/app.py
```

## Dataset

Download from: https://www.kaggle.com/competitions/store-sales-time-series-forecasting

Place files in `data/raw/`:
- `train.csv` — daily sales by store × family
- `test.csv` — forecast horizon
- `stores.csv` — store metadata
- `oil.csv` — oil price (Ecuador economy proxy)
- `holidays_events.csv` — national/regional/local holidays

## Project Structure

```
demand-forecast/
├── data/
│   ├── raw/                  # Kaggle CSVs (git-ignored)
│   └── processed/            # Feature-engineered parquet files
├── notebooks/
│   └── 01_eda.ipynb          # Exploratory analysis
├── src/
│   ├── ingestion/
│   │   ├── loader.py         # Data loading & validation
│   │   └── simulator.py      # Live data stream simulator
│   ├── features/
│   │   ├── pipeline.py       # Full feature engineering pipeline
│   │   └── feature_store.py  # Feature definitions & lag builder
│   ├── models/
│   │   ├── base.py           # Abstract base model
│   │   ├── prophet_model.py  # Facebook Prophet wrapper
│   │   ├── lgbm_model.py     # LightGBM model
│   │   ├── lstm_model.py     # PyTorch LSTM model
│   │   ├── ensemble.py       # Stacking ensemble
│   │   └── train_all.py      # Train & register all models
│   ├── evaluation/
│   │   └── metrics.py        # RMSE, MAPE, WAPE, coverage
│   ├── api/
│   │   ├── main.py           # FastAPI app
│   │   ├── schemas.py        # Pydantic request/response models
│   │   └── predictor.py      # Model loading & inference
│   ├── dashboard/
│   │   └── app.py            # Streamlit dashboard
│   └── monitoring/
│       └── drift.py          # Evidently drift detection
├── tests/
│   ├── test_features.py
│   ├── test_models.py
│   └── test_api.py
├── docker-compose.yml
├── Dockerfile.api
├── Dockerfile.dashboard
├── requirements.txt
└── config.yaml
```
