
from pathlib import Path
import json

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_FILE = Path("data/processed/cicids2017_cleaned.csv")
FEATURE_FILE = Path("data/reports/selected_features.json")
OUTPUT_DIR = Path("data/processed/splits")

TEST_SIZE = 0.20
RANDOM_STATE = 42


def prepare_training():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(FEATURE_FILE, encoding="utf-8") as f:
        feature_report = json.load(f)

    features = feature_report["selected_features"]

    print("Loading cleaned dataset...")

    df = pd.read_csv(
        DATA_FILE,
        low_memory=False
    )

    required = features + ["Label", "BinaryLabel"]

    missing_columns = [
        col for col in required if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Keep only selected features and targets.
    df = df[required].copy()

    # Convert invalid and infinite feature values to NaN.
    X = df[features].apply(
        pd.to_numeric,
        errors="coerce"
    )

    X = X.replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    # Remove rows with invalid targets only.
    valid_targets = (
        df["Label"].notna()
        & df["BinaryLabel"].notna()
    )

    X = X.loc[valid_targets]
    labels = df.loc[valid_targets, "Label"]
    binary_labels = df.loc[valid_targets, "BinaryLabel"]

    print("Total valid records:", f"{len(X):,}")
    print("Selected features:", len(features))

    # Binary split.
    X_train_b, X_test_b, y_train_b, y_test_b = (
        train_test_split(
            X,
            binary_labels,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=binary_labels
        )
    )

    # Multiclass: classes with too few records for
    # a stratified split cannot be evaluated reliably.
    class_counts = labels.value_counts()

    supported_classes = class_counts[
        class_counts >= 2
    ].index

    multiclass_mask = labels.isin(supported_classes)

    X_multi = X.loc[multiclass_mask]
    y_multi = labels.loc[multiclass_mask]

    X_train_m, X_test_m, y_train_m, y_test_m = (
        train_test_split(
            X_multi,
            y_multi,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y_multi
        )
    )

    # Save binary training/testing data.
    pd.concat(
        [X_train_b, y_train_b.rename("BinaryLabel")],
        axis=1
    ).to_csv(
        OUTPUT_DIR / "binary_train.csv",
        index=False
    )

    pd.concat(
        [X_test_b, y_test_b.rename("BinaryLabel")],
        axis=1
    ).to_csv(
        OUTPUT_DIR / "binary_test.csv",
        index=False
    )

    # Save multiclass training/testing data.
    pd.concat(
        [X_train_m, y_train_m.rename("Label")],
        axis=1
    ).to_csv(
        OUTPUT_DIR / "multiclass_train.csv",
        index=False
    )

    pd.concat(
        [X_test_m, y_test_m.rename("Label")],
        axis=1
    ).to_csv(
        OUTPUT_DIR / "multiclass_test.csv",
        index=False
    )

    # Save split metadata.
    metadata = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "selected_features": features,
        "feature_count": len(features),
        "binary_train_records": len(X_train_b),
        "binary_test_records": len(X_test_b),
        "multiclass_train_records": len(X_train_m),
        "multiclass_test_records": len(X_test_m),
        "excluded_multiclass_classes": (
            class_counts[class_counts < 2].to_dict()
        )
    }

    with open(
        OUTPUT_DIR / "split_metadata.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=4)

    print("\nTRAIN/TEST PREPARATION COMPLETED")
    print("Binary train:", f"{len(X_train_b):,}")
    print("Binary test:", f"{len(X_test_b):,}")
    print("Multiclass train:", f"{len(X_train_m):,}")
    print("Multiclass test:", f"{len(X_test_m):,}")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    prepare_training()
