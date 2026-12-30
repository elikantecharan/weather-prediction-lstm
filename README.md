# Weather Forecasting Using LSTM

[![Major Project](https://img.shields.io/badge/B.Tech-Major_Project_Report-0ea5e9.svg)](https://github.com/elikantecharan/weather-prediction-lstm)
[![Department](https://img.shields.io/badge/Department-AI_%26_ML-purple.svg)](https://github.com/elikantecharan/weather-prediction-lstm)
[![Live Web App](https://img.shields.io/badge/Live-GitHub_Pages-brightgreen.svg)](https://elikantecharan.github.io/weather-prediction-lstm/)
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Backend-Flask-black.svg)](https://flask.palletsprojects.com/)

A time-series weather forecasting application built around **Long Short-Term Memory (LSTM)** neural networks, developed as a Major Project in the **Department of Artificial Intelligence & Machine Learning** at **J.B Institute of Engineering & Technology** (2025–2026).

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
- **Lightweight CLI Evaluation (`main.py` & `src/lstm_model.py`):** Quick temperature-only sequence evaluation script computing MAE and RMSE from `data/weather_data.csv` using `LSTMWeatherPredictor` (simulated recursive weights for fast testing without TensorFlow).
- **Flask REST API (`app.py`):** Serves predictions from saved `weather_lstm.h5` and `scaler.pkl` artifacts when present, with an automatic analytical fallback simulation if model files are absent.
- **Interactive Web Dashboard (`index.html`, `style.css`, `scripts.js`):** Modern UI with Chart.js visualization, multi-day forecasting, and client-side fallback mode.

---

## Project Structure

```text
weather-prediction-lstm/
├── app.py                 # Flask REST API server (/health, /predict)
├── train_model.py         # Keras/TensorFlow multi-feature LSTM training pipeline
├── main.py                # CLI evaluation script using src/lstm_model.py
├── src/
│   └── lstm_model.py      # Custom MinMaxScaler and lightweight LSTMWeatherPredictor
├── data/
│   └── weather_data.csv   # Historical time-series weather dataset
├── index.html             # Frontend web dashboard layout
├── style.css              # Modern UI styling
├── scripts.js             # Frontend API client, fallback logic, and Chart.js renderer
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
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

### 2. Run the CLI Evaluation Script

```bash
python main.py
```

### 3. Train the Keras LSTM Model (Optional)

Requires a CSV containing `tempC`, `humidity`, `windspeedKmph`, `pressure`, and `precipMM` columns:

```bash
python train_model.py
```

This generates `weather_lstm.h5` and `scaler.pkl` for use by `app.py`.

### 4. Start the Flask Backend Server

```bash
python app.py
```

Runs on `http://127.0.0.1:5000`. Open `index.html` in a browser to use the dashboard.

---

## API Reference

### `GET /health`

Returns server status and whether a trained model file is loaded.

```json
{
  "status": "ok",
  "model_loaded": false
}
```

### `POST /predict`

**Request body (JSON, all fields optional with defaults):**

```json
{
  "temperature": 25,
  "humidity": 60,
  "wind_speed": 15,
  "pressure": 1013,
  "precipitation": 0,
  "forecast_days": 3
}
```

**Response fields:** `predicted_temperature`, `predicted_humidity`, `rain_probability`, `wind_speed_forecast`, `condition_label`, `condition_icon`, `confidence`, and `series` (`temperature`, `humidity`, `windSpeed`).

---

## Evaluation Metrics

- **Mean Squared Error (MSE)** — training loss in `train_model.py`
- **Mean Absolute Error (MAE)** — reported by `main.py`
- **Root Mean Squared Error (RMSE)** — reported by `main.py`
