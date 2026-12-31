import os
import numpy as np
import pandas as pd


class MinMaxScalerCustom:
    """Min-Max scaler for time-series sequence data."""

    def __init__(self):
        self.min = None
        self.max = None

    def fit_transform(self, data):
        self.min = np.min(data, axis=0)
        self.max = np.max(data, axis=0)
        return (data - self.min) / (self.max - self.min + 1e-8)

    def inverse_transform(self, scaled_data):
        return scaled_data * (self.max - self.min + 1e-8) + self.min


class BaselineSequencePredictor:
    """Lightweight CLI evaluator comparing a naive persistence baseline against weighted sequence averaging.

    NOTE: This module does NOT train a TensorFlow LSTM model. Use train_model.py
    with a larger multi-year dataset to train the real Keras LSTM network.
    """

    def __init__(self, sequence_length: int = 3):
        if sequence_length < 1:
            raise ValueError("sequence_length must be at least 1.")
        self.sequence_length = sequence_length
        self.scaler = MinMaxScalerCustom()
        raw_weights = np.array([0.20, 0.35, 0.45])
        if sequence_length == 3:
            self.weights = raw_weights
        else:
            linear = np.arange(1, sequence_length + 1, dtype=float)
            self.weights = linear / linear.sum()

    def create_sequences(self, data):
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i : i + self.sequence_length])
            y.append(data[i + self.sequence_length])
        return np.array(X), np.array(y)

    def evaluate(self, csv_path: str):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Weather dataset not found: {csv_path}")

        df = pd.read_csv(csv_path)
        if "tempC" not in df.columns:
            raise ValueError("Dataset must contain a 'tempC' column.")

        temperatures = df["tempC"].astype(float).values.reshape(-1, 1)
        if len(temperatures) <= self.sequence_length + 2:
            raise ValueError("Dataset does not have enough rows for train/test split.")

        scaled_temp = self.scaler.fit_transform(temperatures)
        X, y = self.create_sequences(scaled_temp)

        split_idx = int(len(X) * 0.8)
        X_test, y_test = X[split_idx:], y[split_idx:]

        weighted_scaled = np.array([np.sum(seq.flatten() * self.weights) for seq in X_test]).reshape(-1, 1)
        naive_scaled = np.array([seq[-1, 0] for seq in X_test]).reshape(-1, 1)

        actual_temp = self.scaler.inverse_transform(y_test)
        weighted_pred = self.scaler.inverse_transform(weighted_scaled)
        naive_pred = self.scaler.inverse_transform(naive_scaled)

        weighted_mae = float(np.mean(np.abs(actual_temp - weighted_pred)))
        weighted_rmse = float(np.sqrt(np.mean((actual_temp - weighted_pred) ** 2)))
        naive_mae = float(np.mean(np.abs(actual_temp - naive_pred)))
        naive_rmse = float(np.sqrt(np.mean((actual_temp - naive_pred) ** 2)))

        return {
            "actual": actual_temp.flatten(),
            "weighted_pred": weighted_pred.flatten(),
            "naive_pred": naive_pred.flatten(),
            "weighted_mae": weighted_mae,
            "weighted_rmse": weighted_rmse,
            "naive_mae": naive_mae,
            "naive_rmse": naive_rmse,
        }


# Backwards-compatible alias
LSTMWeatherPredictor = BaselineSequencePredictor


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(os.path.dirname(current_dir), "data", "weather_data.csv")
    metrics = BaselineSequencePredictor(sequence_length=3).evaluate(data_path)
    print(f"Naive baseline  — MAE: {metrics['naive_mae']:.2f} C | RMSE: {metrics['naive_rmse']:.2f} C")
    print(f"Weighted avg    — MAE: {metrics['weighted_mae']:.2f} C | RMSE: {metrics['weighted_rmse']:.2f} C")
