
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"

EVALUATION_FILE = OUTPUT_DIR / "evaluation_results.csv"
HISTORY_FILE = OUTPUT_DIR / "training_history.csv"


def load_and_validate_csv(file_path, required_columns):
    """Load a CSV file and validate its required columns."""

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    data = pd.read_csv(file_path)

    if data.empty:
        raise ValueError(f"CSV file is empty: {file_path}")

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in {file_path.name}: {missing_columns}"
        )

    return data


def create_prediction_plot():
    data = load_and_validate_csv(
        EVALUATION_FILE,
        ["actual_temperature_K", "predicted_temperature_K"]
    )

    actual = data["actual_temperature_K"]
    predicted = data["predicted_temperature_K"]

    plt.figure(figsize=(9, 6))
    plt.scatter(actual, predicted, alpha=0.6, label="Model Predictions")

    minimum = min(actual.min(), predicted.min())
    maximum = max(actual.max(), predicted.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        label="Perfect Prediction"
    )

    plt.xlabel("Actual Temperature (K)")
    plt.ylabel("Predicted Temperature (K)")
    plt.title("AeroTwin: Actual vs Predicted Temperature")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = OUTPUT_DIR / "prediction_plot.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Prediction plot saved: {output_path}")


def create_training_loss_plot():
    history = load_and_validate_csv(
        HISTORY_FILE,
        ["epoch", "training_loss", "validation_loss"]
    )

    plt.figure(figsize=(9, 6))

    plt.plot(
        history["epoch"],
        history["training_loss"],
        label="Training Loss"
    )

    plt.plot(
        history["epoch"],
        history["validation_loss"],
        label="Validation Loss"
    )

    plt.ylim(bottom=0)
    plt.xlabel("Training Epoch")
    plt.ylabel("Mean Squared Error Loss")
    plt.title("AeroTwin: Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = OUTPUT_DIR / "training_loss_plot.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Training loss plot saved: {output_path}")


def main():
    print("\n" + "=" * 55)
    print("AEROTWIN - MODEL VISUALIZATION")
    print("=" * 55)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    create_prediction_plot()
    create_training_loss_plot()

    print("\nVISUALIZATION COMPLETED SUCCESSFULLY")
    print("=" * 55)


if __name__ == "__main__":
    main()
