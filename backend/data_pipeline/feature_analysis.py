
from pathlib import Path
import json

import numpy as np
import pandas as pd

INPUT_FILE = Path("data/processed/cicids2017_cleaned.csv")
REPORT_DIR = Path("data/reports")

SAMPLE_PER_CHUNK = 10_000
CHUNK_SIZE = 100_000
CORRELATION_THRESHOLD = 0.98
RANDOM_STATE = 42


def analyze_features():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    samples = []
    missing_counts = {}
    unique_values = {}
    total_rows = 0

    print("Starting feature analysis...")

    # Scan the complete dataset and collect a reproducible sample.
    for chunk in pd.read_csv(
        INPUT_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        total_rows += len(chunk)

        feature_columns = [
            col for col in chunk.columns
            if col not in ("Label", "BinaryLabel")
        ]

        if not unique_values:
            unique_values = {
                col: set() for col in feature_columns
            }

            missing_counts = {
                col: 0 for col in feature_columns
            }

        for col in feature_columns:

            numeric = pd.to_numeric(
                chunk[col],
                errors="coerce"
            )

            numeric = numeric.replace(
                [np.inf, -np.inf],
                np.nan
            )

            missing_counts[col] += int(numeric.isna().sum())

            unique_values[col].update(
                numeric.dropna().unique()
            )

        # Fixed random seed for reproducibility.
        sample = chunk.sample(
            n=min(SAMPLE_PER_CHUNK, len(chunk)),
            random_state=RANDOM_STATE
        )

        samples.append(
            sample[feature_columns].apply(
                pd.to_numeric,
                errors="coerce"
            ).replace([np.inf, -np.inf], np.nan)
        )

        print(f"Scanned {total_rows:,} records...")

    # Combine the sampled records.
    X = pd.concat(samples, ignore_index=True)

    # Identify constant and all-missing features using full scan.
    constant_features = [
        col for col, values in unique_values.items()
        if len(values) <= 1
    ]

    all_missing_features = [
        col for col, values in unique_values.items()
        if len(values) == 0
    ]

    # Build feature summary.
    feature_summary = []

    for col in X.columns:

        feature_summary.append({
            "feature": col,
            "missing_count_full_dataset": missing_counts[col],
            "unique_values_full_dataset": len(unique_values[col]),
            "sample_mean": X[col].mean(),
            "sample_std": X[col].std(),
            "sample_min": X[col].min(),
            "sample_max": X[col].max()
        })

    summary_df = pd.DataFrame(feature_summary)

    summary_df.to_csv(
        REPORT_DIR / "feature_analysis.csv",
        index=False
    )

    # Correlation analysis.
    correlation = X.corr(method="pearson")

    correlation.to_csv(
        REPORT_DIR / "feature_correlation.csv"
    )

    # Find highly correlated pairs.
    upper_triangle = correlation.where(
        np.triu(
            np.ones(correlation.shape),
            k=1
        ).astype(bool)
    )

    correlated_pairs = []

    for col in upper_triangle.columns:

        for row in upper_triangle.index:

            value = upper_triangle.loc[row, col]

            if pd.notna(value) and abs(value) >= CORRELATION_THRESHOLD:

                correlated_pairs.append({
                    "feature_1": row,
                    "feature_2": col,
                    "correlation": round(float(value), 5)
                })

    correlated_df = pd.DataFrame(
        correlated_pairs,
        columns=["feature_1", "feature_2", "correlation"]
    )

    correlated_df.to_csv(
        REPORT_DIR / "high_correlation_pairs.csv",
        index=False
    )

    report = {
        "total_records_scanned": total_rows,
        "total_features": len(X.columns),
        "sample_records": len(X),
        "constant_features": constant_features,
        "all_missing_features": all_missing_features,
        "features_with_missing_values": {
            col: count
            for col, count in missing_counts.items()
            if count > 0
        },
        "high_correlation_threshold": CORRELATION_THRESHOLD,
        "high_correlation_pair_count": len(correlated_pairs),
        "note": (
            "Correlation analysis uses a reproducible sample. "
            "Correlated features are reported, not automatically removed."
        )
    }

    with open(
        REPORT_DIR / "feature_analysis_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\n" + "=" * 60)
    print("FEATURE ANALYSIS COMPLETED")
    print("=" * 60)

    print("Total records scanned:", f"{total_rows:,}")
    print("Total features:", len(X.columns))
    print("Sample records:", f"{len(X):,}")
    print("Constant features:", constant_features)
    print("All-missing features:", all_missing_features)
    print("Highly correlated pairs:", len(correlated_pairs))

    print("\nReports saved in:", REPORT_DIR)


if __name__ == "__main__":
    analyze_features()
