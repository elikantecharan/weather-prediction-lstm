# Weather Forecasting Using LSTM

[![CI](https://github.com/elikantecharan/weather-prediction-lstm/actions/workflows/ci.yml/badge.svg)](https://github.com/elikantecharan/weather-prediction-lstm/actions/workflows/ci.yml)
[![Major Project](https://img.shields.io/badge/B.Tech-Major_Project_Report-0ea5e9.svg)](https://github.com/elikantecharan/weather-prediction-lstm)
[![Department](https://img.shields.io/badge/Department-AI_%26_ML-purple.svg)](https://github.com/elikantecharan/weather-prediction-lstm)
[![Live Web App](https://img.shields.io/badge/Live-GitHub_Pages-brightgreen.svg)](https://elikantecharan.github.io/weather-prediction-lstm/)
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Backend-Flask-black.svg)](https://flask.palletsprojects.com/)

A time-series weather forecasting application built around **Long Short-Term Memory (LSTM)** neural networks, developed as a Major Project in the **Department of Artificial Intelligence & Machine Learning** at **J.B Institute of Engineering & Technology** (2025–2026).


![Weather Forecasting Dashboard Screenshot](docs/screenshot.png)

---

## Major Project Team & Mentors

- **Team Members:**
  - **E. Charan** (`22671A7312`)
  - M. Vishnuvardhan (`22671A7333`)
  - P. Vignesh Goud (`22671A7341`)
  - M. Trisha (`22671A7336`)
- **Guide & Mentor:** Mr. Md. Mahebub Ali (*Assistant Professor*)
- **Head of Department:** Dr. Gurrampally Kumar (*Associate Professor & HOD*)
- **Institution:** J.B Institute of Engineering & Technology (UGC Autonomous), Hyderabad

---

## Key Features

- **Keras/TensorFlow LSTM Training Pipeline (`train_model.py`):** Stacked LSTM architecture (`LSTM(64) -> Dropout(0.2) -> LSTM(32) -> Dropout(0.2) -> Dense(16, relu) -> Dense(5)`) with `SEQ_LEN = 3` and `MinMaxScaler` across 5 target columns (`tempC`, `humidity`, `windspeedKmph`, `pressure`, `precipMM`).
- **Baseline CLI Comparison (`main.py` & `src/lstm_model.py`):** Compares a naive persistence baseline (`tomorrow = today`) against a 3-day weighted moving average on `data/weather_data.csv` (`tempC`), reporting MAE and RMSE without requiring TensorFlow.
- **Validated Flask REST API (`app.py`):** Exposes `GET /health` and `POST /predict` with strict input range validation (`400` on invalid inputs) and an explicit `"mode"` field (`"lstm_model"` when `weather_lstm.h5` & `scaler.pkl` are loaded, or `"fallback_simulation"` when model artifacts are absent).
- **Interactive Web Dashboard (`index.html`, `style.css`, `scripts.js`):** Modern UI with Chart.js visualization and multi-day forecasting.
- **Automated Tests & CI:** Includes `tests/test_app.py` run via GitHub Actions on Python 3.11.

---

## Project Structure

```text
weather-prediction-lstm/
├── .github/workflows/ci.yml  # Automated pytest & CLI smoke-test workflow
├── app.py                    # Flask REST API server (/health, /predict) with validation
├── train_model.py            # Keras/TensorFlow multi-feature LSTM training pipeline
├── main.py                   # CLI baseline comparison (naive vs weighted moving average)
├── src/
│   └── lstm_model.py         # Custom MinMaxScaler and BaselineSequencePredictor
├── tests/
│   └── test_app.py           # Flask API, input validation, and evaluator tests
├── data/
│   └── weather_data.csv      # 20-day sample weather dataset
├── index.html                # Frontend web dashboard layout
├── style.css                 # Modern UI styling
├── scripts.js                # Frontend API client, fallback logic, and Chart.js renderer
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## Live Demo & Quick Start

- **Live Web App:** [https://elikantecharan.github.io/weather-prediction-lstm/](https://elikantecharan.github.io/weather-prediction-lstm/)

### 1. Install Python Dependencies

```bash
git clone https://github.com/elikantecharan/weather-prediction-lstm.git
cd weather-prediction-lstm
pip install -r requirements.txt
```

### 2. Run the Baseline Evaluation CLI

```bash
python main.py
```

### 3. Train the Keras LSTM Model (Optional)

The included `data/weather_data.csv` has 20 sample daily rows. For real model accuracy, supply a larger multi-year historical CSV containing `tempC`, `humidity`, `windspeedKmph`, `pressure`, and `precipMM`, then run:

```bash
python train_model.py
```

This generates `weather_lstm.h5` and `scaler.pkl` for `app.py` to switch from `"fallback_simulation"` to `"lstm_model"` mode.

### 4. Start the Flask Backend Server & Run Tests

```bash
python app.py
python -m pytest -v
```

---

## API Reference

### `GET /health`

```json
{
  "status": "ok",
  "model_loaded": false,
  "mode": "fallback_simulation"
}
```

### `POST /predict`

**Request body (JSON, all fields optional with defaults):**
- `temperature`: `-60` to `65` (default `25`)
- `humidity`: `0` to `100` (default `60`)
- `wind_speed`: `0` to `250` (default `15`)
- `pressure`: `800` to `1100` (default `1013`)
- `precipitation`: `0` to `500` (default `0`)
- `forecast_days`: `1` to `14` (default `1`)

**Response fields:** `mode`, `predicted_temperature`, `predicted_humidity`, `rain_probability`, `wind_speed_forecast`, `condition_label`, `condition_icon`, `confidence`, and `series` (`temperature`, `humidity`, `windSpeed`). Invalid values return HTTP `400` with `{"error": "..."}`.
