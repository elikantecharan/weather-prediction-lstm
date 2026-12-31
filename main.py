import os

from src.lstm_model import BaselineSequencePredictor


def main() -> None:
    print("=" * 65)
    print("   WEATHER TIME-SERIES BASELINE EVALUATION (SAMPLE DATASET)")
    print("=" * 65)

    data_path = os.path.join(os.path.dirname(__file__), "data", "weather_data.csv")
    predictor = BaselineSequencePredictor(sequence_length=3)
    results = predictor.evaluate(data_path)

    print("\nNote: Evaluates lightweight baselines on data/weather_data.csv (tempC).")
    print("      Use train_model.py with a larger dataset to train the Keras LSTM.\n")

    print("Evaluation Metrics:")
    print(
        f"  Naive Persistence (tomorrow = today) : "
        f"MAE = {results['naive_mae']:.2f} C | RMSE = {results['naive_rmse']:.2f} C"
    )
    print(
        f"  Weighted Moving Average (3-day)      : "
        f"MAE = {results['weighted_mae']:.2f} C | RMSE = {results['weighted_rmse']:.2f} C"
    )

    print("\nTest Sequence Forecast Comparison:")
    print("-" * 64)
    print(f"  {'Day':<6} | {'Actual (C)':<12} | {'Naive (C)':<12} | {'Weighted Avg (C)':<16}")
    print("-" * 64)
    for idx, (actual, naive, weighted) in enumerate(
        zip(results["actual"], results["naive_pred"], results["weighted_pred"]),
        start=1,
    ):
        print(f"  Day {idx:<2} | {actual:<12.1f} | {naive:<12.1f} | {weighted:<16.1f}")
    print("-" * 64)


if __name__ == "__main__":
    main()
