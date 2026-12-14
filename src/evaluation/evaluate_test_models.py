from pathlib import Path
import numpy as np
import tensorflow as tf
from src.models.pi_lstm import PhysicsInformedLSTM

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results"

SEQUENCE_FILE = RESULTS_DIR / "sequences_FD001.npz"


# ============================================================
# MODEL FILES
# ============================================================

MODELS = {"Baseline": RESULTS_DIR / "pi_lstm_FD001_baseline.keras",
    "Exp4": RESULTS_DIR / "pi_lstm_FD001_exp4.keras",
    "Exp5": RESULTS_DIR / "pi_lstm_FD001_exp5.keras",
    "Exp8": RESULTS_DIR / "pi_lstm_FD001_exp8.keras",
}


# ============================================================
# METRICS
# ============================================================

def calculate_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def calculate_mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def calculate_nasa_score(y_true, y_pred):
    """
    NASA C-MAPSS scoring function.

    Positive error:
        prediction < actual
        (late prediction / underestimation)

    Negative error:
        prediction > actual
        (early prediction / overestimation)
    """

    error = y_pred - y_true

    score = np.where(
        error < 0,
        np.exp(-error / 13.0) - 1.0,
        np.exp(error / 10.0) - 1.0
    )

    return np.sum(score)


# ============================================================
# LOAD TEST DATA
# ============================================================

print("=" * 70)
print("FD001 HELD-OUT TEST EVALUATION")
print("=" * 70)

data = np.load(SEQUENCE_FILE)

X_test = data["X_test"]
y_test = data["y_test"]
test_engine_ids = data["test_engine_ids"]

print()
print("Test data:")
print(f"X_test shape       : {X_test.shape}")
print(f"y_test shape       : {y_test.shape}")
print(f"Test engines       : {len(test_engine_ids)}")
print(f"RUL range          : {y_test.min():.1f} -> {y_test.max():.1f}")

print()
print("=" * 70)


# ============================================================
# EVALUATE MODELS
# ============================================================

results = []


for model_name, model_path in MODELS.items():

    print()
    print(f"Loading {model_name}...")
    print(f"Model: {model_path.name}")

    if not model_path.exists():
        print("ERROR: Model file not found.")
        continue

    model = tf.keras.models.load_model(
    model_path,
    custom_objects={
        "PhysicsInformedLSTM": PhysicsInformedLSTM
    },
    compile=False
    )
    predictions = model.predict(
        X_test,
        verbose=0
    ).reshape(-1)

    rmse = calculate_rmse(
        y_test,
        predictions
    )

    mae = calculate_mae(
        y_test,
        predictions
    )

    nasa_score = calculate_nasa_score(
        y_test,
        predictions
    )

    results.append({
        "model": model_name,
        "rmse": rmse,
        "mae": mae,
        "nasa_score": nasa_score
    })

    print(f"RMSE       : {rmse:.4f}")
    print(f"MAE        : {mae:.4f}")
    print(f"NASA Score : {nasa_score:.4f}")


# ============================================================
# FINAL COMPARISON
# ============================================================

print()
print()
print("=" * 70)
print("FINAL FD001 TEST RESULTS")
print("=" * 70)

print(
    f"{'Model':<12}"
    f"{'RMSE':>12}"
    f"{'MAE':>12}"
    f"{'NASA Score':>16}"
)

print("-" * 70)

for result in results:

    print(
        f"{result['model']:<12}"
        f"{result['rmse']:>12.4f}"
        f"{result['mae']:>12.4f}"
        f"{result['nasa_score']:>16.4f}"
    )

print("=" * 70)


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

output = {
    "y_test": y_test,
    "test_engine_ids": test_engine_ids,
}

for model_name, model_path in MODELS.items():

    if not model_path.exists():
        continue

    model = tf.keras.models.load_model(
    model_path,
    custom_objects={
        "PhysicsInformedLSTM": PhysicsInformedLSTM
    },
    compile=False
)
    predictions = model.predict(
        X_test,
        verbose=0
    ).reshape(-1)

    output[f"{model_name}_predictions"] = predictions


output_file = RESULTS_DIR / "fd001_test_predictions.npz"

np.savez(
    output_file,
    **output
)

print()
print(f"Predictions saved to:")
print(output_file)