from pathlib import Path

import numpy as np
import tensorflow as tf

from src.models.pi_lstm import PhysicsInformedLSTM


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results"

SEQUENCES_FILE = RESULTS_DIR / "sequences_FD001.npz"

BASELINE_MODEL = RESULTS_DIR / "pi_lstm_FD001_baseline.keras"

PHYSICS_MODEL = RESULTS_DIR / "pi_lstm_FD001_exp4.keras"


# ============================================================
# Maintenance cost assumptions
# ============================================================

ACCEPTABLE_ERROR = 10.0

EARLY_COST = 1.0
ACCEPTABLE_COST = 0.0
LATE_COST = 5.0


# ============================================================
# NASA score
# ============================================================

def nasa_score(y_true, y_pred):

    error = y_pred - y_true

    score = np.where(
        error < 0,
        np.exp(-error / 13.0) - 1.0,
        np.exp(error / 10.0) - 1.0,
    )

    return np.sum(score)


# ============================================================
# Maintenance decision
# ============================================================

def maintenance_decision(error):

    if error < -ACCEPTABLE_ERROR:
        return "Early maintenance", EARLY_COST

    elif error > ACCEPTABLE_ERROR:
        return "Late maintenance", LATE_COST

    else:
        return "Acceptable decision", ACCEPTABLE_COST


# ============================================================
# Evaluate one model
# ============================================================

def evaluate_model(model_name, model_path, X_test, y_test):

    print("\n" + "-" * 70)
    print(f"Model: {model_name}")
    print(f"File : {model_path.name}")
    print("-" * 70)

    model = tf.keras.models.load_model(
        model_path,
        custom_objects={
            "PhysicsInformedLSTM": PhysicsInformedLSTM
        },
        compile=False,
    )

    y_pred = model.predict(
        X_test,
        verbose=0,
    ).reshape(-1)

    # --------------------------------------------------------
    # Prediction metrics
    # --------------------------------------------------------

    error = y_pred - y_test

    rmse = np.sqrt(
        np.mean(error ** 2)
    )

    mae = np.mean(
        np.abs(error)
    )

    nasa = nasa_score(
        y_test,
        y_pred,
    )

    # --------------------------------------------------------
    # Maintenance decisions
    # --------------------------------------------------------

    decisions = []
    costs = []

    for prediction_error in error:

        decision, cost = maintenance_decision(
            prediction_error
        )

        decisions.append(decision)
        costs.append(cost)

    costs = np.asarray(costs)

    early_count = sum(
        decision == "Early maintenance"
        for decision in decisions
    )

    acceptable_count = sum(
        decision == "Acceptable decision"
        for decision in decisions
    )

    late_count = sum(
        decision == "Late maintenance"
        for decision in decisions
    )

    total_cost = np.sum(costs)

    average_cost = np.mean(costs)

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print(f"RMSE                 : {rmse:.4f}")
    print(f"MAE                  : {mae:.4f}")
    print(f"NASA Score           : {nasa:.4f}")

    print("\nMaintenance decisions:")

    print(
        f"  Early maintenance  : {early_count}"
    )

    print(
        f"  Acceptable          : {acceptable_count}"
    )

    print(
        f"  Late maintenance    : {late_count}"
    )

    print(
        f"  Total cost          : {total_cost:.2f}"
    )

    print(
        f"  Average cost/engine : {average_cost:.4f}"
    )

    return {
        "model": model_name,
        "y_pred": y_pred,
        "rmse": rmse,
        "mae": mae,
        "nasa": nasa,
        "early": early_count,
        "acceptable": acceptable_count,
        "late": late_count,
        "total_cost": total_cost,
        "average_cost": average_cost,
    }


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("FD001 MAINTENANCE DECISION COMPARISON")
    print("Baseline vs Physics-Informed LSTM")
    print("=" * 70)

    # --------------------------------------------------------
    # Load FD001 test data
    # --------------------------------------------------------

    print("\n[1/3] Loading FD001 test data...")

    data = np.load(SEQUENCES_FILE)

    X_test = data["X_test"].astype(np.float32)
    y_test = data["y_test"].astype(np.float32)

    engine_ids = data["test_engine_ids"]

    print(f"X_test : {X_test.shape}")
    print(f"y_test : {y_test.shape}")
    print(f"Engines: {len(engine_ids)}")

    # --------------------------------------------------------
    # Cost assumptions
    # --------------------------------------------------------

    print("\nMaintenance cost assumptions:")

    print(
        f"  Acceptable error : +/- {ACCEPTABLE_ERROR:.1f} cycles"
    )

    print(
        f"  Early cost       : {EARLY_COST:.1f}"
    )

    print(
        f"  Acceptable cost  : {ACCEPTABLE_COST:.1f}"
    )

    print(
        f"  Late cost        : {LATE_COST:.1f}"
    )

    # --------------------------------------------------------
    # Evaluate both models
    # --------------------------------------------------------

    print("\n[2/3] Evaluating models...")

    baseline = evaluate_model(
        "Baseline",
        BASELINE_MODEL,
        X_test,
        y_test,
    )

    physics = evaluate_model(
        "Physics-Informed Exp4",
        PHYSICS_MODEL,
        X_test,
        y_test,
    )

    # --------------------------------------------------------
    # Final comparison
    # --------------------------------------------------------

    print("\n[3/3] Final comparison")

    print("\n" + "=" * 90)

    print(
        f"{'Model':<22}"
        f"{'RMSE':>12}"
        f"{'MAE':>12}"
        f"{'NASA':>14}"
        f"{'Total Cost':>14}"
    )

    print("-" * 90)

    for result in [baseline, physics]:

        print(
            f"{result['model']:<22}"
            f"{result['rmse']:>12.4f}"
            f"{result['mae']:>12.4f}"
            f"{result['nasa']:>14.2f}"
            f"{result['total_cost']:>14.2f}"
        )

    print("=" * 90)

    # --------------------------------------------------------
    # Cost difference
    # --------------------------------------------------------

    cost_difference = (
        physics["total_cost"]
        - baseline["total_cost"]
    )

    print("\nCost comparison:")

    print(
        f"Baseline total cost         : "
        f"{baseline['total_cost']:.2f}"
    )

    print(
        f"Physics-Informed total cost : "
        f"{physics['total_cost']:.2f}"
    )

    print(
        f"Difference                  : "
        f"{cost_difference:+.2f}"
    )

    if cost_difference < 0:

        print(
            "\nPhysics-Informed model has lower "
            "maintenance decision cost."
        )

    elif cost_difference > 0:

        print(
            "\nBaseline has lower "
            "maintenance decision cost."
        )

    else:

        print(
            "\nBoth models have the same "
            "maintenance decision cost."
        )

    print("\nMaintenance comparison complete.")


if __name__ == "__main__":
    main()