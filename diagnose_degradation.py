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

previous_true = y_true[:-1]
current_true = y_true[1:]

degradation = (
    valid &
    (previous_true < 125.0) &
    (current_true < 125.0)
)

prediction_change = current_pred - previous_pred

changes = prediction_change[degradation]

print("==============================================")
print("DEGRADATION TRAJECTORY DIAGNOSTIC")
print("==============================================")

print(f"Degradation pairs       : {len(changes)}")
print(f"Mean prediction change  : {np.mean(changes):.4f}")
print(f"Mean absolute change    : {np.mean(np.abs(changes)):.4f}")
print(f"Mean decrease          : {np.mean(changes[changes < 0]):.4f}")
print(f"Mean increase           : {np.mean(changes[changes > 0]):.4f}")

print()
print("CHANGE MAGNITUDE")
print("----------------------------------------------")
print(f"|change| > 0.5          : {np.sum(np.abs(changes) > 0.5)}")
print(f"|change| > 1.0          : {np.sum(np.abs(changes) > 1.0)}")
print(f"|change| > 1.5          : {np.sum(np.abs(changes) > 1.5)}")
print(f"|change| > 2.0          : {np.sum(np.abs(changes) > 2.0)}")

print()
print("INCREASES DURING DEGRADATION")
print("----------------------------------------------")
print(f"Prediction increases    : {np.sum(changes > 0)}")
print(f"Increase rate           : {100*np.mean(changes > 0):.2f}%")

print("==============================================")
