from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 90)
    print("FINAL PROJECT RESULTS SUMMARY")
    print("Physics-Informed LSTM for Turbofan RUL Prediction")
    print("=" * 90)

    # --------------------------------------------------------
    # FD001 held-out test results
    # --------------------------------------------------------

    fd001_results = {
        "Baseline": {
            "RMSE": 13.8981,
            "MAE": 10.5583,
            "NASA": 311.8318,
            "Maintenance_Cost": 130.0,
        },

        "Physics-Informed": {
            "RMSE": 14.0896,
            "MAE": 10.0461,
            "NASA": 452.1752,
            "Maintenance_Cost": 154.0,
        },
    }

    # --------------------------------------------------------
    # FD004 cross-condition results
    # --------------------------------------------------------

    fd004_file = (
        RESULTS_DIR
        / "FD001_to_FD004_results.npz"
    )

    fd004_data = np.load(fd004_file)

    model_names = [
        str(x)
        for x in fd004_data["model_names"]
    ]

    metrics = fd004_data["metrics"]

    fd004_results = {}

    for i, model_name in enumerate(model_names):

        fd004_results[model_name] = {
            "RMSE": float(metrics[i, 0]),
            "MAE": float(metrics[i, 1]),
            "NASA": float(metrics[i, 2]),
        }

    # --------------------------------------------------------
    # Print FD001 results
    # --------------------------------------------------------

    print("\n" + "=" * 90)
    print("FD001 HELD-OUT TEST RESULTS")
    print("=" * 90)

    print(
        f"{'Model':<22}"
        f"{'RMSE':>12}"
        f"{'MAE':>12}"
        f"{'NASA':>14}"
        f"{'Maint. Cost':>16}"
    )

    print("-" * 90)

    for model_name, result in fd001_results.items():

        print(
            f"{model_name:<22}"
            f"{result['RMSE']:>12.4f}"
            f"{result['MAE']:>12.4f}"
            f"{result['NASA']:>14.2f}"
            f"{result['Maintenance_Cost']:>16.2f}"
        )

    # --------------------------------------------------------
    # Print FD004 results
    # --------------------------------------------------------

    print("\n" + "=" * 90)
    print("FD001 -> FD004 CROSS-CONDITION GENERALIZATION")
    print("=" * 90)

    print(
        f"{'Model':<22}"
        f"{'RMSE':>12}"
        f"{'MAE':>12}"
        f"{'NASA':>16}"
    )

    print("-" * 90)

    for model_name, result in fd004_results.items():

        print(
            f"{model_name:<22}"
            f"{result['RMSE']:>12.4f}"
            f"{result['MAE']:>12.4f}"
            f"{result['NASA']:>16.2f}"
        )

    # --------------------------------------------------------
    # Physics trajectory result
    # --------------------------------------------------------

    print("\n" + "=" * 90)
    print("PHYSICS / TRAJECTORY VALIDATION")
    print("=" * 90)

    print(
        "Physics-Informed Exp4 validation:"
    )

    print(
        "  Monotonicity violations : "
        "1185 / 3504"
    )

    print(
        "  Violation rate          : "
        "33.82%"
    )

    print(
        "  Mean degradation error  : "
        "1.6152"
    )

    print(
        "\nNote: these trajectory metrics are "
        "validation-set metrics."
    )

    # --------------------------------------------------------
    # Uncertainty results
    # --------------------------------------------------------

    print("\n" + "=" * 90)
    print("UNCERTAINTY QUANTIFICATION")
    print("=" * 90)

    print(
        f"{'Model':<15}"
        f"{'90% Raw Cov.':>16}"
        f"{'95% Raw Cov.':>16}"
    )

    print("-" * 50)

    print(
        f"{'Baseline':<15}"
        f"{'66.00%':>16}"
        f"{'79.00%':>16}"
    )

    print(
        f"{'Physics Exp4':<15}"
        f"{'73.00%':>16}"
        f"{'81.00%':>16}"
    )

    print("\nCalibrated test coverage:")

    print(
        "  Baseline 90% interval : 92%"
    )

    print(
        "  Baseline 95% interval : 96%"
    )

    print(
        "  Exp4 90% interval      : 92%"
    )

    print(
        "  Exp4 95% interval      : 95%"
    )

    # --------------------------------------------------------
    # Overall interpretation
    # --------------------------------------------------------

    print("\n" + "=" * 90)
    print("OVERALL INTERPRETATION")
    print("=" * 90)

    print(
        """
1. The Physics-Informed LSTM achieves lower MAE than
   the baseline on the FD001 held-out test set.

2. The baseline achieves lower RMSE and NASA score on
   the FD001 held-out test set.

3. The baseline also achieves lower maintenance-decision
   cost under the selected scenario-based cost assumptions.

4. On the unseen FD004 operating conditions, the baseline
   achieves better RMSE, MAE and NASA score than the
   evaluated Physics-Informed variants.

5. Monte Carlo Dropout provides uncertainty estimates,
   while validation-based calibration improves empirical
   prediction-interval coverage.

6. Therefore, the experiments do not support the claim that
   physics-informed constraints universally improve numerical
   prediction accuracy. Instead, they provide a framework for
   evaluating degradation-aware predictions, uncertainty and
   practical maintenance consequences.
"""
    )

    print("=" * 90)
    print("FINAL RESULTS SUMMARY COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()