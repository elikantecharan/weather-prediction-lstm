# app.py - Flask API Backend for Weather Forecasting Using LSTM
import os
import pickle
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

model = None
scaler = None

try:
    from tensorflow.keras.models import load_model

    if os.path.exists("weather_lstm.h5"):
        model = load_model("weather_lstm.h5", compile=False)
    if os.path.exists("scaler.pkl"):
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
except Exception as e:
    print(f"Notice: Trained LSTM artifacts not loaded ({e}). Running in fallback mode.")

TARGET_COLS = ["tempC", "humidity", "windspeedKmph", "pressure", "precipMM"]
SEQ_LEN = 3


def _parse_float(data: dict, key: str, default: float, min_val: float, max_val: float) -> float:
    raw = data.get(key, default)
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{key}' must be a valid number.") from exc
    if not (min_val <= value <= max_val):
        raise ValueError(f"'{key}' must be between {min_val} and {max_val}.")
    return value


def _parse_int(data: dict, key: str, default: int, min_val: int, max_val: int) -> int:
    raw = data.get(key, default)
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{key}' must be a valid integer.") from exc
    if not (min_val <= value <= max_val):
        raise ValueError(f"'{key}' must be between {min_val} and {max_val}.")
    return value


@app.route("/health", methods=["GET"])
def health():
    using_model = model is not None and scaler is not None
    return jsonify(
        {
            "status": "ok",
            "model_loaded": using_model,
            "mode": "lstm_model" if using_model else "fallback_simulation",
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    try:
        temp = _parse_float(data, "temperature", 25.0, -60.0, 65.0)
        hum = _parse_float(data, "humidity", 60.0, 0.0, 100.0)
        wind = _parse_float(data, "wind_speed", 15.0, 0.0, 250.0)
        pressure = _parse_float(data, "pressure", 1013.0, 800.0, 1100.0)
        precip = _parse_float(data, "precipitation", 0.0, 0.0, 500.0)
        days = _parse_int(data, "forecast_days", 1, 1, 14)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    current_features = [temp, hum, wind, pressure, precip]
    using_model = model is not None and scaler is not None
    forecasts_inv = []

    if using_model:
        scaled_curr = scaler.transform([current_features])[0]
        input_seq = np.array([[scaled_curr] * SEQ_LEN])
        for _ in range(days):
            pred_scaled = model.predict(input_seq, verbose=0)
            forecasts_inv.append(pred_scaled[0])
            input_seq = np.append(input_seq[:, 1:, :], [pred_scaled], axis=1)
        forecasts_inv = scaler.inverse_transform(forecasts_inv)
    else:
        for i in range(days):
            rng = np.random.default_rng(i + int(abs(temp) * 10))
            delta_temp = (rng.random() - 0.48) * 1.5
            delta_hum = (rng.random() - 0.5) * 3.0
            delta_wind = (rng.random() - 0.5) * 2.0
            delta_precip = max(0.0, precip + (rng.random() - 0.6) * 1.2)

            t = temp + delta_temp
            h = max(0.0, min(100.0, hum + delta_hum))
            w = max(0.0, wind + delta_wind)
            p = max(0.0, delta_precip)
            forecasts_inv.append([t, h, w, pressure, p])

    res_temp = [round(float(f[0]), 1) for f in forecasts_inv]
    res_hum = [round(float(f[1]), 1) for f in forecasts_inv]
    res_wind = [round(float(f[2]), 1) for f in forecasts_inv]
    res_precip = [round(float(f[4]), 1) for f in forecasts_inv]

    avg_precip = sum(res_precip) / len(res_precip)
    rain_prob = max(10, min(100, int(avg_precip * 20)))

    if rain_prob > 60:
        cond_label = "Rainy"
        cond_icon = "🌧️"
    elif rain_prob > 30:
        cond_label = "Cloudy"
        cond_icon = "☁️"
    else:
        cond_label = "Sunny"
        cond_icon = "☀️"

    return jsonify(
        {
            "mode": "lstm_model" if using_model else "fallback_simulation",
            "predicted_temperature": round(sum(res_temp) / len(res_temp), 1) if days > 1 else res_temp[0],
            "predicted_humidity": round(sum(res_hum) / len(res_hum), 1) if days > 1 else res_hum[0],
            "rain_probability": rain_prob,
            "wind_speed_forecast": round(sum(res_wind) / len(res_wind), 1) if days > 1 else res_wind[0],
            "condition_label": cond_label,
            "condition_icon": cond_icon,
            "confidence": max(60, 95 - days * 2),
            "series": {
                "temperature": res_temp,
                "humidity": res_hum,
                "windSpeed": res_wind,
            },
        }
    )


if __name__ == "__main__":
    app.run(debug=False, port=5000)
