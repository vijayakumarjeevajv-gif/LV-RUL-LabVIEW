import numpy as np

data = np.load(r"results\trajectory_predictions_FD001.npz")

y_true = data["y_true"]
y_pred = data["y_pred"]
engine_ids = data["engine_ids"]
end_cycles = data["end_cycles"]

previous_true = y_true[:-1]
current_true = y_true[1:]

previous_pred = y_pred[:-1]
current_pred = y_pred[1:]

same_engine = engine_ids[:-1] == engine_ids[1:]
consecutive = end_cycles[1:] == end_cycles[:-1] + 1

valid = same_engine & consecutive

degradation = (
    valid &
    (previous_true < 125.0) &
    (current_true < 125.0)
)

true_change = current_true - previous_true
pred_change = current_pred - previous_pred

true_changes = true_change[degradation]
pred_changes = pred_change[degradation]

print("==============================================")
print("TRUE vs PREDICTED TRAJECTORY DIAGNOSTIC")
print("==============================================")

print("DEGRADATION REGION")
print("----------------------------------------------")

print(f"Pairs                   : {len(true_changes)}")

print()
print("TRUE RUL")
print(f"Mean change             : {np.mean(true_changes):.4f}")
print(f"Mean absolute change    : {np.mean(np.abs(true_changes)):.4f}")
print(f"Unique change values    : {np.unique(true_changes)}")

print()
print("PREDICTED RUL")
print(f"Mean change             : {np.mean(pred_changes):.4f}")
print(f"Mean absolute change    : {np.mean(np.abs(pred_changes)):.4f}")

print()
print("ABSOLUTE CHANGE COMPARISON")
print("----------------------------------------------")

print(f"True |change| > 1.0     : {np.sum(np.abs(true_changes) > 1.0)}")
print(f"Pred |change| > 1.0     : {np.sum(np.abs(pred_changes) > 1.0)}")

print(f"True |change| > 1.5     : {np.sum(np.abs(true_changes) > 1.5)}")
print(f"Pred |change| > 1.5     : {np.sum(np.abs(pred_changes) > 1.5)}")

print(f"True |change| > 2.0     : {np.sum(np.abs(true_changes) > 2.0)}")
print(f"Pred |change| > 2.0     : {np.sum(np.abs(pred_changes) > 2.0)}")

print("==============================================")
