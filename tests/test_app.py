import os
import pytest

from app import app
from src.lstm_model import BaselineSequencePredictor

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "weather_data.csv")


def test_health_endpoint():
    client = app.test_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "ok"
    assert body["mode"] in ("lstm_model", "fallback_simulation")


def test_predict_valid_request():
    client = app.test_client()
    resp = client.post(
        "/predict",
        json={
            "temperature": 28,
            "humidity": 65,
            "wind_speed": 12,
            "pressure": 1012,
            "precipitation": 1.5,
            "forecast_days": 3,
        },
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["mode"] in ("lstm_model", "fallback_simulation")
    assert len(body["series"]["temperature"]) == 3
    assert len(body["series"]["humidity"]) == 3
    assert len(body["series"]["windSpeed"]) == 3
    assert 10 <= body["rain_probability"] <= 100


@pytest.mark.parametrize(
    "payload",
    [
        {"humidity": 150},
        {"forecast_days": 0},
        {"forecast_days": 30},
        {"temperature": "not-a-number"},
        {"pressure": 500},
    ],
)
def test_predict_invalid_inputs_return_400(payload):
    client = app.test_client()
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_baseline_evaluator_uses_tempc_column():
    results = BaselineSequencePredictor(sequence_length=3).evaluate(DATA_PATH)
    assert len(results["actual"]) > 0
    assert len(results["actual"]) == len(results["naive_pred"]) == len(results["weighted_pred"])
    assert results["naive_mae"] >= 0
    assert results["weighted_mae"] >= 0
