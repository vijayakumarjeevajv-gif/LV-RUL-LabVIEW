from pathlib import Path
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

prediction_file = (
    PROJECT_ROOT
    / "results"
    / "trajectory_predictions_FD001.npz"
)


data = np.load(prediction_file)

y_true = data["y_true"]
y_pred = data["y_pred"]
engine_ids = data["engine_ids"]
end_cycles = data["end_cycles"]


print("=" * 70)
print("TRAJECTORY DIAGNOSTIC - FD001")
print("=" * 70)

print(f"Total validation samples : {len(y_pred)}")


previous_prediction = y_pred[:-1]
current_prediction = y_pred[1:]

previous_target = y_true[:-1]
current_target = y_true[1:]

same_engine = engine_ids[:-1] == engine_ids[1:]

consecutive_cycle = (
    end_cycles[1:]
    == end_cycles[:-1] + 1
)

valid_pair = same_engine & consecutive_cycle


prediction_change = (
    current_prediction
    - previous_prediction
)


degradation_region = (
    (previous_target < 125.0)
    | (current_target < 125.0)
)


degradation_pair = (
    (previous_target < 125.0)
    & (current_target < 125.0)
)


valid_degradation = (
    valid_pair
    & degradation_pair
)


valid_healthy = (
    valid_pair
    & ~degradation_region
)


violations = (
    prediction_change > 0
)


print()
print("Overall")
print("-" * 70)

total_pairs = np.sum(valid_pair)
total_violations = np.sum(
    violations & valid_pair
)

print(f"Valid consecutive pairs : {total_pairs}")
print(f"Total violations        : {total_violations}")

if total_pairs > 0:
    print(
        f"Violation rate         : "
        f"{100.0 * total_violations / total_pairs:.2f}%"
    )


print()
print("Healthy / capped region")
print("-" * 70)

healthy_pairs = np.sum(valid_healthy)
healthy_violations = np.sum(
    violations & valid_healthy
)

print(f"Valid pairs             : {healthy_pairs}")
print(f"Violations              : {healthy_violations}")

if healthy_pairs > 0:
    print(
        f"Violation %            : "
        f"{100.0 * healthy_violations / healthy_pairs:.2f}%"
    )


print()
print("Degradation region")
print("-" * 70)

degradation_pairs = np.sum(valid_degradation)
degradation_violations = np.sum(
    violations & valid_degradation
)

print(f"Valid pairs             : {degradation_pairs}")
print(f"Violations              : {degradation_violations}")

if degradation_pairs > 0:
    print(
        f"Violation %            : "
        f"{100.0 * degradation_violations / degradation_pairs:.2f}%"
    )


print()
print("Degradation prediction changes")
print("-" * 70)

degradation_changes = prediction_change[
    valid_degradation
]

if len(degradation_changes) > 0:

    print(
        f"Mean prediction change : "
        f"{np.mean(degradation_changes):.4f}"
    )

    print(
        f"Mean absolute change   : "
        f"{np.mean(np.abs(degradation_changes)):.4f}"
    )

    print(
        f"Mean decrease          : "
        f"{np.mean(degradation_changes[degradation_changes < 0]):.4f}"
    )

    increases = degradation_changes[
        degradation_changes > 0
    ]

    if len(increases) > 0:
        print(
            f"Mean increase          : "
            f"{np.mean(increases):.4f}"
        )

    for threshold in [0.5, 1.0, 1.5, 2.0]:

        count = np.sum(
            np.abs(degradation_changes) > threshold
        )

        print(
            f"|change| > {threshold:<3}         : "
            f"{count}"
        )

    print(
        f"Prediction increases  : "
        f"{np.sum(degradation_changes > 0)}"
    )

    print(
        f"Increase rate         : "
        f"{100.0 * np.mean(degradation_changes > 0):.2f}%"
    )


print()
print("True vs predicted degradation")
print("-" * 70)

true_changes = (
    current_target[valid_degradation]
    - previous_target[valid_degradation]
)

pred_changes = (
    current_prediction[valid_degradation]
    - previous_prediction[valid_degradation]
)

if len(true_changes) > 0:

    print()
    print("TRUE RUL")

    print(
        f"Mean change            : "
        f"{np.mean(true_changes):.4f}"
    )

    print(
        f"Mean absolute change   : "
        f"{np.mean(np.abs(true_changes)):.4f}"
    )

    print(
        f"Unique change values   : "
        f"{np.unique(true_changes)}"
    )

    print()
    print("PREDICTED RUL")

    print(
        f"Mean change            : "
        f"{np.mean(pred_changes):.4f}"
    )

    print(
        f"Mean absolute change   : "
        f"{np.mean(np.abs(pred_changes)):.4f}"
    )


print()
print("=" * 70)
print("DIAGNOSTIC COMPLETE")
print("=" * 70)
