
from pathlib import Path
import json
import time

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

BASE_DIR = Path("data/processed/splits")
MODEL_DIR = Path("backend/models")
REPORT_DIR = Path("data/reports")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_ESTIMATORS = 100



def load_training_data(filename, target):
    path = BASE_DIR / filename

    print(f"\nLoading {path}...")

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path, low_memory=False)

    target_columns = ["Label", "BinaryLabel"]

    if target not in df.columns:
        raise ValueError(f"Target column {target} missing.")

    # Separate the target.
    y = df[target].copy()

    # Remove BOTH target columns from model inputs.
    X = df.drop(columns=target_columns, errors="ignore")

    # Convert features to numeric.
    X = X.apply(pd.to_numeric, errors="coerce")

    # Replace infinite values with missing values.
    X = X.replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    # Check that features exist.
    if X.empty:
        raise ValueError("No input features available.")

    if X.columns.duplicated().any():
        raise ValueError("Duplicate feature names detected.")

    if y.isna().any():
        raise ValueError("Missing target values detected.")

    if y.astype(str).str.strip().eq("").any():
        raise ValueError("Empty target labels detected.")

    y = y.astype(str).str.strip()

    print("Training records:", f"{len(X):,}")
    print("Input features:", X.shape[1])
    print("Target:", target)
    print("Classes:", y.nunique())

    return X, y



def build_model():
    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=N_ESTIMATORS,
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=1
            )
        )
    ])


def train_classifier(name, train_file, target):

    print("\n" + "=" * 65)
    print(f"TRAINING {name.upper()} CLASSIFIER")
    print("=" * 65)

    start_time = time.time()

    X_train, y_train = load_training_data(
        train_file,
        target
    )

    print("Training records:", f"{len(X_train):,}")
    print("Features:", X_train.shape[1])
    print("Classes:", y_train.nunique())

    print("\nClass distribution:")
    print(y_train.value_counts().to_string())

    model = build_model()

    print("\nStarting Random Forest training...")

    model.fit(X_train, y_train)

    model_path = MODEL_DIR / f"{name}_model.joblib"

    joblib.dump(
        {
            "pipeline": model,
            "feature_names": list(X_train.columns),
            "target": target,
            "model_type": name,
            "random_state": RANDOM_STATE
        },
        model_path,
        compress=3
    )

    elapsed = time.time() - start_time

    result = {
        "model": name,
        "target": target,
        "training_records": len(X_train),
        "feature_count": X_train.shape[1],
        "classes": [
            str(value)
            for value in model.named_steps[
                "classifier"
            ].classes_
        ],
        "estimators": N_ESTIMATORS,
        "training_seconds": round(elapsed, 2),
        "model_path": str(model_path)
    }

    print("\nTraining completed!")
    print("Model saved:", model_path)
    print("Training time:", round(elapsed / 60, 2), "minutes")

    del X_train, y_train

    return result


def main():

    results = []

    binary_result = train_classifier(
        name="binary",
        train_file="binary_train.csv",
        target="BinaryLabel"
    )

    results.append(binary_result)

    multiclass_result = train_classifier(
        name="multiclass",
        train_file="multiclass_train.csv",
        target="Label"
    )

    results.append(multiclass_result)

    with open(
        REPORT_DIR / "training_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    print("\n" + "=" * 65)
    print("ALL MODEL TRAINING COMPLETED")
    print("=" * 65)

    print("Models saved in:", MODEL_DIR)
    print("Training report:", REPORT_DIR / "training_report.json")


if __name__ == "__main__":
    main()
