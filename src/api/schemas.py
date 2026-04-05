"""
src/api/schemas.py
Pydantic request/response models for the FastAPI endpoints.
"""

from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import date


class ForecastRequest(BaseModel):
    store_nbr: int = Field(..., ge=1, description="Store number")
    family: str = Field(..., min_length=1, description="Product family")
    start_date: date = Field(..., description="Forecast start date (YYYY-MM-DD)")
    horizon_days: int = Field(..., ge=1, le=90, description="Number of days to forecast")
    model: str = Field(default="lgbm", description="Model name to use")
    include_intervals: bool = Field(default=False, description="Include prediction intervals")


class BatchForecastRequest(BaseModel):
    requests: List[ForecastRequest]


class ForecastPoint(BaseModel):
    date: str
    predicted_sales: float
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None


class ForecastResponse(BaseModel):
    store_nbr: int
    family: str
    model: str
    forecast: List[ForecastPoint]


class BatchForecastResponse(BaseModel):
    responses: List[ForecastResponse]


class HealthResponse(BaseModel):
    status: str
    loaded_models: List[str]
    version: str = "1.0.0"


class ActualPoint(BaseModel):
    date: str
    sales: float


class ModelInfo(BaseModel):
    name: str
    loaded: bool
