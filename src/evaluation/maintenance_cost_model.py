"""
Maintenance-decision cost model for FD001 RUL predictions.

This converts RUL prediction errors into simple maintenance
decision categories and associated scenario-based costs.

The same cost assumptions are applied to every model so that
the comparison is fair.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results"

PREDICTIONS_FILE = RESULTS_DIR / "predictions_FD001.npz"

OUTPUT_CSV = RESULTS_DIR / "maintenance_cost_results_FD001.csv"


# ============================================================
# Maintenance decision assumptions
# ============================================================

# Difference between predicted RUL and true RUL.
#
# error = predicted RUL - true RUL
#
# Negative error:
#   Model predicts less RUL than actually available.
#   This represents EARLY maintenance.
#
# Positive error:
#   Model predicts more RUL than actually available.
#   This represents LATE maintenance.

ACCEPTABLE_ERROR = 10.0

# Scenario-based costs.
#
# These are not dataset-provided costs.
# They are explicit assumptions used only to demonstrate
# maintenance-decision impact.

EARLY_MAINTENANCE_COST = 1.0
ACCEPTABLE_DECISION_COST = 0.0
LATE_MAINTENANCE_COST = 5.0


# ============================================================
# Load predictions
# ============================================================

def load_predictions():

    if not PREDICTIONS_FILE.exists():

        raise FileNotFoundError(
            f"Prediction file not found:\n"
            f"{PREDICTIONS_FILE}"
        )

    data = np.load(PREDICTIONS_FILE)

    required_keys = [
        "y_true",
        "y_pred",
        "engine_ids",
        "end_cycles",
    ]

    for key in required_keys:

        if key not in data:

            raise KeyError(
                f"Required key '{key}' is missing "
                f"from {PREDICTIONS_FILE}"
            )

    return (
        data["y_true"].astype(np.float64),
        data["y_pred"].astype(np.float64),
        data["engine_ids"].astype(np.int32),
        data["end_cycles"].astype(np.int32),
    )


# ============================================================
# Classify maintenance decision
# ============================================================

def classify_decision(error):

    if error < -ACCEPTABLE_ERROR:

        return "Early maintenance"

    elif error > ACCEPTABLE_ERROR:

        return "Late maintenance"

    else:

        return "Acceptable decision"


# ============================================================
# Calculate cost
# ============================================================

def calculate_cost(decision):

    if decision == "Early maintenance":

        return EARLY_MAINTENANCE_COST

    elif decision == "Late maintenance":

        return LATE_MAINTENANCE_COST

    else:

        return ACCEPTABLE_DECISION_COST


# ============================================================
# Analyze one model
# ============================================================

def analyze_model(
    model_name,
    y_true,
    y_pred,
    engine_ids,
    end_cycles,
):

    errors = y_pred - y_true

    decisions = [
        classify_decision(error)
        for error in errors
    ]

    costs = [
        calculate_cost(decision)
        for decision in decisions
    ]

    result_df = pd.DataFrame(
        {
            "Model": model_name,
            "Engine_ID": engine_ids,
            "End_Cycle": end_cycles,
            "True_RUL": y_true,
            "Predicted_RUL": y_pred,
            "Prediction_Error": errors,
            "Decision": decisions,
            "Maintenance_Cost": costs,
        }
    )

    return result_df


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 75)
    print("MAINTENANCE-DECISION COST MODEL")
    print("NASA C-MAPSS FD001 TEST SET")
    print("=" * 75)

    # --------------------------------------------------------
    # Load baseline prediction file
    # --------------------------------------------------------

    print("\n[1/4] Loading FD001 test predictions...")

    (
        y_true,
        y_pred,
        engine_ids,
        end_cycles,
    ) = load_predictions()

    print(f"Test engines : {len(y_true)}")

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # predictions_FD001.npz contains one model prediction.
    # We first identify which model produced it.
    #
    # The existing prediction file corresponds to the
    # current FD001 evaluation pipeline.
    # --------------------------------------------------------

    print("\n[2/4] Analyzing available prediction set...")

    baseline_results = analyze_model(
        "Model in predictions_FD001.npz",
        y_true,
        y_pred,
        engine_ids,
        end_cycles,
    )

    # --------------------------------------------------------
    # Display assumptions
    # --------------------------------------------------------

    print("\nMaintenance-cost assumptions:")
    print(
        f"  Acceptable error : +/- {ACCEPTABLE_ERROR:.1f} RUL cycles"
    )
    print(
        f"  Early cost       : {EARLY_MAINTENANCE_COST:.1f}"
    )
    print(
        f"  Acceptable cost  : {ACCEPTABLE_DECISION_COST:.1f}"
    )
    print(
        f"  Late cost        : {LATE_MAINTENANCE_COST:.1f}"
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n[3/4] Maintenance decision summary...")

    decision_counts = (
        baseline_results["Decision"]
        .value_counts()
        .to_dict()
    )

    early_count = decision_counts.get(
        "Early maintenance",
        0,
    )

    acceptable_count = decision_counts.get(
        "Acceptable decision",
        0,
    )

    late_count = decision_counts.get(
        "Late maintenance",
        0,
    )

    total_cost = (
        baseline_results["Maintenance_Cost"]
        .sum()
    )

    average_cost = (
        baseline_results["Maintenance_Cost"]
        .mean()
    )

    print(
        f"  Early maintenance     : "
        f"{early_count}"
    )

    print(
        f"  Acceptable decisions  : "
        f"{acceptable_count}"
    )

    print(
        f"  Late maintenance      : "
        f"{late_count}"
    )

    print(
        f"  Total maintenance cost: "
        f"{total_cost:.2f}"
    )

    print(
        f"  Average cost/engine   : "
        f"{average_cost:.4f}"
    )

    # --------------------------------------------------------
    # Save detailed results
    # --------------------------------------------------------

    print("\n[4/4] Saving maintenance analysis...")

    baseline_results.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    print("\nSaved:")
    print(f"  {OUTPUT_CSV}")

    print("\n" + "=" * 75)
    print("MAINTENANCE COST ANALYSIS COMPLETE")
    print("=" * 75)


if __name__ == "__main__":
    main()