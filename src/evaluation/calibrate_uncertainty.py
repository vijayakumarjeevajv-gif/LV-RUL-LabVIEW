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
# TARGET COVERAGES
# ============================================================

TARGET_COVERAGES = {
    "80": 0.80,
    "90": 0.90,
    "95": 0.95,
}


# ============================================================
# MC DROPOUT
# ============================================================

def mc_dropout_predict(model, X, n_passes=100):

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

    return mean_prediction, std_prediction


# ============================================================
# EMPIRICAL CALIBRATION
# ============================================================

def find_calibration_scale(
    y_true,
    mean_prediction,
    std_prediction,
    target_coverage
):
    """
    Find the smallest uncertainty multiplier that achieves
    the requested empirical coverage on the validation set.

    Interval:
        mean +/- z * scale * std
    """

    z = {
        0.80: 1.2816,
        0.90: 1.6449,
        0.95: 1.9600,
    }[target_coverage]

    # Search over a broad range of scale factors.
    scales = np.linspace(
        0.10,
        10.00,
        991
    )

    for scale in scales:

        lower = (
            mean_prediction -
            z * scale * std_prediction
        )

        upper = (
            mean_prediction +
            z * scale * std_prediction
        )

        coverage = np.mean(
            (y_true >= lower) &
            (y_true <= upper)
        )

        if coverage >= target_coverage:

            return scale, coverage

    return scales[-1], coverage


# ============================================================
# INTERVAL METRICS
# ============================================================

def interval_metrics(
    y_true,
    mean_prediction,
    std_prediction,
    scale,
    target_coverage
):

    z = {
        0.80: 1.2816,
        0.90: 1.6449,
        0.95: 1.9600,
    }[target_coverage]

    lower = (
        mean_prediction -
        z * scale * std_prediction
    )

    upper = (
        mean_prediction +
        z * scale * std_prediction
    )

    coverage = np.mean(
        (y_true >= lower) &
        (y_true <= upper)
    ) * 100.0

    width = np.mean(
        upper - lower
    )

    return (
        lower,
        upper,
        coverage,
        width
    )


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("VALIDATION-BASED UNCERTAINTY CALIBRATION — FD001")
print("=" * 70)

data = np.load(SEQUENCE_FILE)

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]
test_engine_ids = data["test_engine_ids"]

print()
print(f"Validation samples : {len(X_val)}")
print(f"Test samples       : {len(X_test)}")
print(f"MC passes          : {N_PASSES}")

print()
print("IMPORTANT:")
print("Calibration uses validation data only.")
print("The FD001 test set remains untouched during calibration.")


# ============================================================
# OUTPUT STORAGE
# ============================================================

summary_rows = []

save_data = {
    "y_test": y_test,
    "test_engine_ids": test_engine_ids,
}


# ============================================================
# MODEL LOOP
# ============================================================

for model_name, model_path in MODELS.items():

    print()
    print("=" * 70)
    print(f"MODEL: {model_name}")
    print("=" * 70)

    if not model_path.exists():
        print("ERROR: Model not found.")
        continue

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print("Loading model...")

    from src.models.pi_lstm import PhysicsInformedLSTM

    model = tf.keras.models.load_model(
        model_path,
        custom_objects={
            "PhysicsInformedLSTM":
                PhysicsInformedLSTM
        },
        compile=False
    )

    # --------------------------------------------------------
    # Validation MC Dropout
    # --------------------------------------------------------

    print("Running MC Dropout on validation set...")

    val_mean, val_std = mc_dropout_predict(
        model,
        X_val,
        N_PASSES
    )

    # --------------------------------------------------------
    # Test MC Dropout
    # --------------------------------------------------------

    print("Running MC Dropout on test set...")

    test_mean, test_std = mc_dropout_predict(
        model,
        X_test,
        N_PASSES
    )

    model_prefix = model_name.lower()

    save_data[
        f"{model_prefix}_test_mean"
    ] = test_mean

    save_data[
        f"{model_prefix}_test_std"
    ] = test_std

    # --------------------------------------------------------
    # Calibration for each target coverage
    # --------------------------------------------------------

    for coverage_name, target in TARGET_COVERAGES.items():

        print()
        print(
            f"Calibrating {coverage_name}% interval..."
        )

        scale, validation_coverage = (
            find_calibration_scale(
                y_val,
                val_mean,
                val_std,
                target
            )
        )

        (
            lower_test,
            upper_test,
            test_coverage,
            test_width
        ) = interval_metrics(
            y_test,
            test_mean,
            test_std,
            scale,
            target
        )

        calibration_error = abs(
            test_coverage - target * 100.0
        )

        print(
            f"Scale factor       : {scale:.4f}"
        )

        print(
            f"Validation coverage: "
            f"{validation_coverage * 100.0:.2f}%"
        )

        print(
            f"Test coverage      : "
            f"{test_coverage:.2f}%"
        )

        print(
            f"Test mean width    : "
            f"{test_width:.4f}"
        )

        print(
            f"Test calibration error: "
            f"{calibration_error:.2f} percentage points"
        )

        # ----------------------------------------------------
        # Save interval
        # ----------------------------------------------------

        save_data[
            f"{model_prefix}_lower_{coverage_name}"
        ] = lower_test

        save_data[
            f"{model_prefix}_upper_{coverage_name}"
        ] = upper_test

        summary_rows.append({
            "Model": model_name,
            "Target_Coverage": target * 100.0,
            "Calibration_Scale": scale,
            "Validation_Coverage": validation_coverage * 100.0,
            "Test_Coverage": test_coverage,
            "Test_Mean_Interval_Width": test_width,
            "Test_Calibration_Error": calibration_error,
        })


# ============================================================
# SAVE RESULTS
# ============================================================

summary = np.array(
    [
        [
            row["Target_Coverage"],
            row["Calibration_Scale"],
            row["Validation_Coverage"],
            row["Test_Coverage"],
            row["Test_Mean_Interval_Width"],
            row["Test_Calibration_Error"],
        ]
        for row in summary_rows
    ],
    dtype=float
)

OUTPUT_NPZ = (
    RESULTS_DIR /
    "calibrated_uncertainty_FD001.npz"
)

np.savez(
    OUTPUT_NPZ,
    summary=summary,
    **save_data
)


# ============================================================
# CSV SUMMARY
# ============================================================

import csv

OUTPUT_CSV = (
    RESULTS_DIR /
    "calibrated_uncertainty_FD001.csv"
)

with open(
    OUTPUT_CSV,
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "Model",
            "Target_Coverage",
            "Calibration_Scale",
            "Validation_Coverage",
            "Test_Coverage",
            "Test_Mean_Interval_Width",
            "Test_Calibration_Error",
        ]
    )

    writer.writeheader()
    writer.writerows(summary_rows)


# ============================================================
# FINAL TABLE
# ============================================================

print()
print()
print("=" * 95)
print("CALIBRATED UNCERTAINTY RESULTS")
print("=" * 95)

print(
    f"{'Model':<12}"
    f"{'Target':>10}"
    f"{'Scale':>12}"
    f"{'Val Cov.':>14}"
    f"{'Test Cov.':>14}"
    f"{'Width':>14}"
    f"{'Cal. Error':>15}"
)

print("-" * 95)

for row in summary_rows:

    print(
        f"{row['Model']:<12}"
        f"{row['Target_Coverage']:>9.0f}%"
        f"{row['Calibration_Scale']:>12.4f}"
        f"{row['Validation_Coverage']:>13.2f}%"
        f"{row['Test_Coverage']:>13.2f}%"
        f"{row['Test_Mean_Interval_Width']:>14.4f}"
        f"{row['Test_Calibration_Error']:>14.2f}"
    )

print("=" * 95)

print()
print("Saved:")
print(OUTPUT_NPZ)
print(OUTPUT_CSV)

print()
print("Calibration complete.")