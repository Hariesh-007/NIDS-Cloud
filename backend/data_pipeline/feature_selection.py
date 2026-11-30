
from pathlib import Path
import json

import numpy as np
import pandas as pd

INPUT_FILE = Path("data/processed/cicids2017_cleaned.csv")
REPORT_DIR = Path("data/reports")

OUTPUT_FILE = REPORT_DIR / "selected_features.json"

CONSTANT_FEATURES = [
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
]

THRESHOLD = 0.98
CHUNK_SIZE = 100_000
SAMPLE_SIZE = 20_000
RANDOM_STATE = 42


def select_features():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    samples = []
    total_rows = 0

    print("Starting feature selection...")

    for chunk in pd.read_csv(
        INPUT_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        total_rows += len(chunk)

        feature_columns = [
            col for col in chunk.columns
            if col not in ("Label", "BinaryLabel")
            and col not in CONSTANT_FEATURES
        ]

        sample = chunk.sample(
            n=min(SAMPLE_SIZE, len(chunk)),
            random_state=RANDOM_STATE
        )

        numeric = sample[feature_columns].apply(
            pd.to_numeric,
            errors="coerce"
        )

        numeric = numeric.replace(
            [np.inf, -np.inf],
            np.nan
        )

        samples.append(numeric)

        print(f"Processed {total_rows:,} records...")

    X = pd.concat(samples, ignore_index=True)

    # Correlation is estimated on a reproducible sample.
    correlation = X.corr().abs()

    upper = correlation.where(
        np.triu(
            np.ones(correlation.shape),
            k=1
        ).astype(bool)
    )

    dropped_correlated = []

    for col in upper.columns:

        correlated = upper[col][upper[col] >= THRESHOLD]

        if len(correlated):
            dropped_correlated.append(col)

    selected_features = [
        col for col in X.columns
        if col not in dropped_correlated
    ]

    report = {
        "dataset_rows": total_rows,
        "original_features": len(X.columns),
        "constant_features_removed": CONSTANT_FEATURES,
        "correlation_threshold": THRESHOLD,
        "correlation_sample_size": len(X),
        "correlated_features_removed": dropped_correlated,
        "selected_features": selected_features,
        "selected_feature_count": len(selected_features),
        "removed_feature_count": (
            len(CONSTANT_FEATURES) + len(dropped_correlated)
        ),
        "selection_note": (
            "Correlation selection is exploratory and sample-based. "
            "Final feature selection must be fitted on training data only."
        )
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nFEATURE SELECTION COMPLETED")
    print("Original features:", len(X.columns) + len(CONSTANT_FEATURES))
    print("Constant features removed:", len(CONSTANT_FEATURES))
    print("Correlated features removed:", len(dropped_correlated))
    print("Selected features:", len(selected_features))
    print("Report:", OUTPUT_FILE)


if __name__ == "__main__":
    select_features()
