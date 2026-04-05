"""
tests/test_api.py
FastAPI integration tests with a mock predictor.
All tests run without trained models on disk.
"""

import pytest
from datetime import date, timedelta
from fastapi.testclient import TestClient

from src.api.schemas import ForecastPoint
from src.api import main as api_main
from src.api.main import app


class MockPredictor:
    def __init__(self):
        self.loaded_models = {"lgbm": True}
        self.models_dir = type("P", (), {"glob": lambda self, p: []})()
        self.proc_dir = type("P", (), {"__truediv__": lambda self, x: type("P", (), {"exists": lambda s: False})()})()
        self.config = {"api": {"default_model": "lgbm"}, "features": {"lags": [7]}}

    def load_model(self, name: str):
        if name not in ("lgbm", "prophet", "lstm", "ensemble"):
            raise FileNotFoundError(f"Model not found: {name}")
        self.loaded_models[name] = True

    def predict(self, req):
        family = req.family.upper()
        if req.store_nbr > 54:
            raise ValueError(f"Invalid store_nbr: {req.store_nbr}")
        if req.horizon_days < 1 or req.horizon_days > 90:
            raise ValueError(f"Invalid horizon_days: {req.horizon_days}")

        points = []
        for i in range(req.horizon_days):
            d = req.start_date + timedelta(days=i)
            val = 100.0 + i * 2.5
            points.append(
                ForecastPoint(
                    date=str(d),
                    predicted_sales=val,
                    lower_bound=val * 0.9 if req.include_intervals else None,
                    upper_bound=val * 1.1 if req.include_intervals else None,
                )
            )
        return points


@pytest.fixture(autouse=True)
def inject_mock_predictor(monkeypatch):
    mock = MockPredictor()
    monkeypatch.setattr(api_main, "predictor", mock)
    yield mock


client = TestClient(app)


class TestHealth:
    def test_status_200(self):
        r = client.get("/health")
        assert r.status_code == 200

    def test_schema(self):
        r = client.get("/health")
        data = r.json()
        assert "status" in data
        assert "loaded_models" in data
        assert isinstance(data["loaded_models"], list)

    def test_status_ok(self):
        r = client.get("/health")
        assert r.json()["status"] == "ok"


class TestForecast:
    @pytest.fixture
    def valid_payload(self):
        return {
            "store_nbr": 1,
            "family": "GROCERY I",
            "start_date": "2024-01-01",
            "horizon_days": 7,
            "model": "lgbm",
            "include_intervals": True,
        }

    def test_200(self, valid_payload):
        r = client.post("/forecast", json=valid_payload)
        assert r.status_code == 200

    def test_response_schema(self, valid_payload):
        r = client.post("/forecast", json=valid_payload)
        data = r.json()
        assert "store_nbr" in data
        assert "family" in data
        assert "model" in data
        assert "forecast" in data
        assert isinstance(data["forecast"], list)

    def test_correct_length(self, valid_payload):
        r = client.post("/forecast", json=valid_payload)
        assert len(r.json()["forecast"]) == 7

    def test_non_negative(self, valid_payload):
        r = client.post("/forecast", json=valid_payload)
        for pt in r.json()["forecast"]:
            assert pt["predicted_sales"] >= 0

    def test_interval_ordering(self, valid_payload):
        r = client.post("/forecast", json=valid_payload)
        for pt in r.json()["forecast"]:
            if pt["lower_bound"] is not None:
                assert pt["lower_bound"] <= pt["predicted_sales"]
                assert pt["predicted_sales"] <= pt["upper_bound"]

    def test_dates_sequential(self, valid_payload):
        r = client.post("/forecast", json=valid_payload)
        dates = [pt["date"] for pt in r.json()["forecast"]]
        assert dates == sorted(dates)

    def test_family_uppercase(self, valid_payload):
        r = client.post("/forecast", json=valid_payload)
        assert r.json()["family"] == "GROCERY I"

    def test_invalid_store_422(self, valid_payload):
        valid_payload["store_nbr"] = 999
        r = client.post("/forecast", json=valid_payload)
        assert r.status_code == 422

    def test_missing_fields_422(self):
        r = client.post("/forecast", json={"store_nbr": 1})
        assert r.status_code == 422

    def test_no_intervals(self, valid_payload):
        valid_payload["include_intervals"] = False
        r = client.post("/forecast", json=valid_payload)
        for pt in r.json()["forecast"]:
            assert pt["lower_bound"] is None
            assert pt["upper_bound"] is None


class TestBatchForecast:
    def test_batch_200(self):
        payload = {
            "requests": [
                {
                    "store_nbr": 1, "family": "AUTO",
                    "start_date": "2024-01-01", "horizon_days": 3,
                    "model": "lgbm", "include_intervals": False,
                },
                {
                    "store_nbr": 2, "family": "GROCERY I",
                    "start_date": "2024-01-01", "horizon_days": 5,
                    "model": "lgbm", "include_intervals": False,
                },
            ]
        }
        r = client.post("/forecast/batch", json=payload)
        assert r.status_code == 200
        data = r.json()
        assert len(data["responses"]) == 2


class TestModels:
    def test_get_models(self):
        r = client.get("/models")
        assert r.status_code == 200
        assert "available" in r.json()
        assert "loaded" in r.json()
