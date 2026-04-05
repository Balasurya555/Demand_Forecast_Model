"""
src/api/main.py
FastAPI application: /health, POST /forecast, POST /forecast/batch,
GET /models, POST /models/{name}/load, GET /actuals
"""

import pandas as pd
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from src.api.schemas import (
    ForecastRequest,
    ForecastResponse,
    BatchForecastRequest,
    BatchForecastResponse,
    HealthResponse,
)
from src.api.predictor import ForecastPredictor


app = FastAPI(
    title="Demand Forecasting API",
    description="Production API for store-sales demand predictions",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = ForecastPredictor()


@app.on_event("startup")
async def startup_event():
    try:
        default_model = predictor.config.get("api", {}).get("default_model", "lgbm")
        predictor.load_model(default_model)
        logger.info(f"Startup: pre-loaded '{default_model}' model")
    except Exception as exc:
        logger.warning(f"Startup: could not pre-load model -- {exc}")


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        loaded_models=list(predictor.loaded_models.keys()),
    )


@app.post("/forecast", response_model=ForecastResponse)
def forecast(req: ForecastRequest):
    try:
        points = predictor.predict(req)
        return ForecastResponse(
            store_nbr=req.store_nbr,
            family=req.family.upper(),
            model=req.model,
            forecast=points,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.error(f"Forecast error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/forecast/batch", response_model=BatchForecastResponse)
def batch_forecast(batch_req: BatchForecastRequest):
    responses = []
    for req in batch_req.requests:
        try:
            points = predictor.predict(req)
            responses.append(
                ForecastResponse(
                    store_nbr=req.store_nbr,
                    family=req.family.upper(),
                    model=req.model,
                    forecast=points,
                )
            )
        except Exception as exc:
            logger.warning(f"Batch: skipped store={req.store_nbr} family={req.family} -- {exc}")
    return BatchForecastResponse(responses=responses)


@app.get("/models")
def get_models():
    available = [
        p.stem.replace("_model", "")
        for p in predictor.models_dir.glob("*_model.pkl")
    ]
    loaded = list(predictor.loaded_models.keys())
    return {"available": available, "loaded": loaded}


@app.post("/models/{name}/load")
def load_model_endpoint(name: str):
    try:
        predictor.load_model(name)
        return {"status": "loaded", "model": name}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/actuals")
def get_actuals(store_nbr: int, family: str, days: int = 30):
    try:
        master_path = predictor.proc_dir / "master.parquet"
        if not master_path.exists():
            raise FileNotFoundError("master.parquet not found")

        df = pd.read_parquet(master_path)
        mask = (
            (df["store_nbr"] == store_nbr)
            & (df["family"].astype(str).str.upper() == family.upper())
            & df["sales"].notna()
        )
        series = df[mask].sort_values("date").tail(days)
        return [
            {"date": str(row["date"].date()), "sales": float(row["sales"])}
            for _, row in series.iterrows()
        ]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
