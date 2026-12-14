from pathlib import Path
import numpy as np
import tensorflow as tf


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"

SEQUENCE_FILE = RESULTS_DIR / "sequences_FD001.npz"

MODELS = {
    "Baseline": RESULTS_DIR / "pi_lstm_FD001_baseline.keras",
    "Exp4": RESULTS_DIR / "pi_lstm_FD001_exp4.keras",
}

N_PASSES = 100


# ============================================================
# MC DROPOUT PREDICTION
# ============================================================

def mc_dropout_predict(model, X, n_passes=100):
    """
    Perform Monte Carlo Dropout inference.

    Dropout remains active during inference by calling the model
    with training=True.
    """

    predictions = []

    for _ in range(n_passes):

        prediction = model(
            X,
            training=True
        ).numpy().reshape(-1)

        predictions.append(prediction)

    predictions = np.asarray(predictions)

    mean_prediction = np.mean(
        predictions,
        axis=0
    )

    std_prediction = np.std(
        predictions,
        axis=0
    )

    return (
        predictions,
        mean_prediction,
        std_prediction
    )


# ============================================================
# LOAD TEST DATA
# ============================================================

print("=" * 70)
print("MONTE CARLO DROPOUT UNCERTAINTY — FD001")
print("=" * 70)

data = np.load(SEQUENCE_FILE)

X_test = data["X_test"]
y_test = data["y_test"]
test_engine_ids = data["test_engine_ids"]

print()
print(f"X_test shape : {X_test.shape}")
print(f"Test engines : {len(test_engine_ids)}")
print(f"MC passes    : {N_PASSES}")


# ============================================================
# RESULTS
# ============================================================

all_results = {}


# ============================================================
# EVALUATE MODELS
# ============================================================

for model_name, model_path in MODELS.items():

    print()
    print("=" * 70)
    print(f"Model: {model_name}")
    print(f"File : {model_path.name}")
    print("=" * 70)

    if not model_path.exists():
        print("ERROR: Model file not found.")
        continue

    print("Loading model...")

    model = tf.keras.models.load_model(
        model_path,
        custom_objects={
            "PhysicsInformedLSTM":
                __import__(
                    "src.models.pi_lstm",
                    fromlist=["PhysicsInformedLSTM"]
                ).PhysicsInformedLSTM
        },
        compile=False
    )

    print("Running MC Dropout...")

    stochastic_predictions, mean_prediction, std_prediction = (
        mc_dropout_predict(
            model,
            X_test,
            N_PASSES
        )
    )

    # --------------------------------------------------------
    # 90% interval
    # --------------------------------------------------------

    lower_90 = (
        mean_prediction -
        1.645 * std_prediction
    )

    upper_90 = (
        mean_prediction +
        1.645 * std_prediction
    )

    # --------------------------------------------------------
    # 95% interval
    # --------------------------------------------------------

    lower_95 = (
        mean_prediction -
        1.96 * std_prediction
    )

    upper_95 = (
        mean_prediction +
        1.96 * std_prediction
    )

    # --------------------------------------------------------
    # Coverage
    # --------------------------------------------------------

    coverage_90 = np.mean(
        (y_test >= lower_90) &
        (y_test <= upper_90)
    ) * 100.0

    coverage_95 = np.mean(
        (y_test >= lower_95) &
        (y_test <= upper_95)
    ) * 100.0

    width_90 = upper_90 - lower_90
    width_95 = upper_95 - lower_95

    mean_width_90 = np.mean(width_90)
    mean_width_95 = np.mean(width_95)

    # --------------------------------------------------------
    # Point prediction metrics
    # --------------------------------------------------------

    rmse = np.sqrt(
        np.mean(
            (y_test - mean_prediction) ** 2
        )
    )

    mae = np.mean(
        np.abs(
            y_test - mean_prediction
        )
    )

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print()
    print("Results:")
    print(f"Mean RMSE             : {rmse:.4f}")
    print(f"Mean MAE              : {mae:.4f}")
    print(f"Mean uncertainty      : {np.mean(std_prediction):.4f}")
    print(f"Median uncertainty    : {np.median(std_prediction):.4f}")
    print()
    print(f"90% Coverage          : {coverage_90:.2f}%")
    print(f"90% Mean Interval     : {mean_width_90:.4f}")
    print()
    print(f"95% Coverage          : {coverage_95:.2f}%")
    print(f"95% Mean Interval     : {mean_width_95:.4f}")

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    all_results[model_name] = {
        "stochastic_predictions": stochastic_predictions,
        "mean_prediction": mean_prediction,
        "std_prediction": std_prediction,
        "lower_90": lower_90,
        "upper_90": upper_90,
        "lower_95": lower_95,
        "upper_95": upper_95,
        "coverage_90": coverage_90,
        "coverage_95": coverage_95,
        "mean_width_90": mean_width_90,
        "mean_width_95": mean_width_95,
    }


# ============================================================
# SAVE ALL RESULTS
# ============================================================

save_data = {
    "y_test": y_test,
    "test_engine_ids": test_engine_ids,
}

for model_name, result in all_results.items():

    prefix = model_name.lower()

    save_data[f"{prefix}_mean"] = (
        result["mean_prediction"]
    )

    save_data[f"{prefix}_std"] = (
        result["std_prediction"]
    )

    save_data[f"{prefix}_lower_90"] = (
        result["lower_90"]
    )

    save_data[f"{prefix}_upper_90"] = (
        result["upper_90"]
    )

    save_data[f"{prefix}_lower_95"] = (
        result["lower_95"]
    )

    save_data[f"{prefix}_upper_95"] = (
        result["upper_95"]
    )


OUTPUT_FILE = (
    RESULTS_DIR /
    "mc_dropout_FD001.npz"
)

np.savez(
    OUTPUT_FILE,
    **save_data
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print()
print("=" * 70)
print("MC DROPOUT SUMMARY")
print("=" * 70)

print(
    f"{'Model':<12}"
    f"{'90% Coverage':>16}"
    f"{'90% Width':>14}"
    f"{'95% Coverage':>16}"
    f"{'95% Width':>14}"
)

print("-" * 72)

for model_name, result in all_results.items():

    print(
        f"{model_name:<12}"
        f"{result['coverage_90']:>15.2f}%"
        f"{result['mean_width_90']:>14.4f}"
        f"{result['coverage_95']:>15.2f}%"
        f"{result['mean_width_95']:>14.4f}"
    )

print("=" * 70)

print()
print("Saved:")
print(OUTPUT_FILE)

print()
print("MC Dropout evaluation complete.")