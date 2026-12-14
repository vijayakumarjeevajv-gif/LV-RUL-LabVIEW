from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cmapss_loader import load_cmapss


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

RESULTS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

train_df, test_df, rul_df = load_cmapss("FD001")

sensor_columns = [
    column for column in train_df.columns
    if column.startswith("sensor_")
]

print("\n" + "=" * 70)
print("C-MAPSS FD001 SENSOR ANALYSIS")
print("=" * 70)

print(f"\nNumber of sensors: {len(sensor_columns)}")


# ============================================================
# 1. BASIC SENSOR STATISTICS
# ============================================================

statistics = []

for sensor in sensor_columns:

    values = train_df[sensor]

    statistics.append({
        "sensor": sensor,
        "mean": values.mean(),
        "std": values.std(),
        "variance": values.var(),
        "min": values.min(),
        "max": values.max(),
        "range": values.max() - values.min(),
        "unique_values": values.nunique()
    })

stats_df = pd.DataFrame(statistics)

print("\nSensor statistics:")
print(stats_df.to_string(index=False))


# ============================================================
# 2. IDENTIFY CONSTANT / NEAR-CONSTANT SENSORS
# ============================================================

print("\n" + "-" * 70)
print("CONSTANT / NEAR-CONSTANT SENSOR ANALYSIS")
print("-" * 70)

constant_sensors = []

for sensor in sensor_columns:

    if train_df[sensor].nunique() <= 1:
        constant_sensors.append(sensor)

print("\nConstant sensors:")

if constant_sensors:
    for sensor in constant_sensors:
        print(f"  {sensor}")
else:
    print("  None")


# ============================================================
# 3. CORRELATION WITH ENGINE CYCLE
# ============================================================

print("\n" + "-" * 70)
print("CORRELATION WITH CYCLE")
print("-" * 70)

cycle_correlations = []

for sensor in sensor_columns:

    correlation = train_df[sensor].corr(train_df["cycle"])

    cycle_correlations.append({
        "sensor": sensor,
        "cycle_correlation": correlation,
        "absolute_cycle_correlation": abs(correlation)
    })

correlation_df = pd.DataFrame(cycle_correlations)

correlation_df = correlation_df.sort_values(
    "absolute_cycle_correlation",
    ascending=False
)

print("\nSensors ranked by absolute correlation with cycle:")
print(correlation_df.to_string(index=False))


# ============================================================
# 4. PER-ENGINE TREND ANALYSIS
# ============================================================

print("\n" + "-" * 70)
print("PER-ENGINE SENSOR TREND ANALYSIS")
print("-" * 70)

trend_results = []

for sensor in sensor_columns:

    correlations = []

    for unit_id, engine_data in train_df.groupby("unit_id"):

        if engine_data[sensor].nunique() > 1:

            corr = engine_data[sensor].corr(
                engine_data["cycle"]
            )

            if not np.isnan(corr):
                correlations.append(corr)

    if correlations:

        trend_results.append({
            "sensor": sensor,
            "mean_engine_trend": np.mean(correlations),
            "median_engine_trend": np.median(correlations),
            "std_engine_trend": np.std(correlations),
            "engines_analyzed": len(correlations)
        })

trend_df = pd.DataFrame(trend_results)

trend_df = trend_df.sort_values(
    "mean_engine_trend"
)

print("\nPer-engine trend results:")
print(trend_df.to_string(index=False))


# ============================================================
# 5. SAVE ANALYSIS TABLES
# ============================================================

stats_df.to_csv(
    RESULTS_DIR / "sensor_statistics_FD001.csv",
    index=False
)

correlation_df.to_csv(
    RESULTS_DIR / "sensor_cycle_correlations_FD001.csv",
    index=False
)

trend_df.to_csv(
    RESULTS_DIR / "sensor_engine_trends_FD001.csv",
    index=False
)

print("\nAnalysis files saved to:")
print(RESULTS_DIR)


# ============================================================
# 6. PLOT SENSOR VARIANCE
# ============================================================

plt.figure(figsize=(12, 6))

plt.bar(
    stats_df["sensor"],
    stats_df["variance"]
)

plt.xticks(rotation=90)

plt.xlabel("Sensor")
plt.ylabel("Variance")

plt.title("FD001 Sensor Variance")

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "sensor_variance_FD001.png",
    dpi=200
)

plt.show()


# ============================================================
# 7. PLOT CYCLE CORRELATIONS
# ============================================================

plot_corr = correlation_df.sort_values(
    "cycle_correlation"
)

plt.figure(figsize=(12, 6))

plt.bar(
    plot_corr["sensor"],
    plot_corr["cycle_correlation"]
)

plt.axhline(
    0,
    linewidth=1
)

plt.xticks(rotation=90)

plt.xlabel("Sensor")
plt.ylabel("Correlation with Cycle")

plt.title("FD001 Sensor-Cycle Correlation")

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "sensor_cycle_correlation_FD001.png",
    dpi=200
)

plt.show()


# ============================================================
# 8. SENSOR TREND EXAMPLES
# ============================================================

# Select a few sensors with the strongest absolute
# cycle correlation for visualization.

top_sensors = correlation_df.head(4)["sensor"].tolist()

# Select representative engines.
selected_engines = [1, 2, 3]

for sensor in top_sensors:

    plt.figure(figsize=(10, 6))

    for engine in selected_engines:

        engine_data = train_df[
            train_df["unit_id"] == engine
        ]

        plt.plot(
            engine_data["cycle"],
            engine_data[sensor],
            label=f"Engine {engine}"
        )

    plt.xlabel("Cycle")
    plt.ylabel(sensor)

    plt.title(
        f"{sensor} degradation trend - FD001"
    )

    plt.legend()

    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / f"{sensor}_trend_FD001.png",
        dpi=200
    )

    plt.show()


print("\n" + "=" * 70)
print("SENSOR ANALYSIS COMPLETE")
print("=" * 70)