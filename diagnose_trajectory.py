import numpy as np

data = np.load(r"results\trajectory_predictions_FD001.npz")

y_true = data["y_true"]
y_pred = data["y_pred"]
engine_ids = data["engine_ids"]
end_cycles = data["end_cycles"]

previous_pred = y_pred[:-1]
current_pred = y_pred[1:]

same_engine = engine_ids[:-1] == engine_ids[1:]
consecutive = end_cycles[1:] == end_cycles[:-1] + 1
valid = same_engine & consecutive

prediction_increase = current_pred > previous_pred

violations = valid & prediction_increase

# Split violations by true RUL region
previous_true = y_true[:-1]
current_true = y_true[1:]

healthy = valid & (previous_true >= 125.0) & (current_true >= 125.0)

transition = valid & (
    ((previous_true >= 125.0) & (current_true < 125.0)) |
    ((previous_true < 125.0) & (current_true >= 125.0))
)

degradation = valid & (previous_true < 125.0) & (current_true < 125.0)

print("==============================================")
print("MONOTONICITY VIOLATION DIAGNOSTIC")
print("==============================================")

print(f"Total valid pairs       : {np.sum(valid)}")
print(f"Total violations        : {np.sum(violations)}")

print()
print("VIOLATIONS BY TRUE-RUL REGION")
print("----------------------------------------------")

for name, region in [
    ("Healthy / capped", healthy),
    ("125 -> degradation transition", transition),
    ("Degradation region", degradation)
]:
    region_pairs = np.sum(region)
    region_violations = np.sum(region & violations)

    rate = (
        100.0 * region_violations / region_pairs
        if region_pairs > 0 else 0.0
    )

    print(f"{name}")
    print(f"  Valid pairs   : {region_pairs}")
    print(f"  Violations    : {region_violations}")
    print(f"  Violation %   : {rate:.2f}%")
    print()

print("==============================================")
