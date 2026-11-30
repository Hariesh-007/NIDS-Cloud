
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "data/processed/splits"
MODEL_DIR = ROOT / "backend/models/experiments"
REPORT_DIR = ROOT / "data/reports/experiments"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Label"
RANDOM_STATE = 42


def load_data():

    print("Loading multiclass training dataset...")

    df = pd.read_csv(
        SPLIT_DIR / "multiclass_train.csv",
        low_memory=False
    )

    y = df[TARGET]

    X = df.drop(columns=[TARGET])

    X = X.apply(pd.to_numeric, errors="coerce")

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return X, y


def build_model(class_weight):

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
                n_estimators=100,
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight=class_weight,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=1
            )
        )
    ])


def evaluate(name, model, X_val, y_val):

    print(f"\nEvaluating {name}...")

    start = time.time()

    predictions = model.predict(X_val)

    elapsed = time.time() - start

    accuracy = accuracy_score(y_val, predictions)

    precision = precision_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        y_val,
        predictions,
        output_dict=True,
        zero_division=0
    )

    results = {
        "experiment": name,
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "prediction_seconds": round(elapsed, 2),
        "classification_report": report
    }

    print(f"Accuracy:     {accuracy:.5f}")
    print(f"Macro F1:     {f1:.5f}")
    print(f"Macro Recall: {recall:.5f}")

    return results


def main():

    X, y = load_data()

    print("\nDataset records:", len(X))
    print("Features:", X.shape[1])
    print("Classes:", y.nunique())

    print("\nClass distribution:")
    print(y.value_counts().to_string())

    # Validation data comes only from the training partition.
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nExperiment training records:", len(X_train))
    print("Validation records:", len(X_val))

    # Calculate weights using experiment training data only.
    counts = y_train.value_counts()

    # Square-root inverse-frequency weighting, capped
    # to avoid excessively large weights for tiny classes.
    weights = {
        label: min(
            20.0,
            float(np.sqrt(len(y_train) / count))
        )
        for label, count in counts.items()
    }

    experiments = [
        (
            "balanced_subsample",
            "balanced_subsample"
        ),
        (
            "custom_capped_weights",
            weights
        )
    ]

    results = []

    for name, class_weight in experiments:

        print("\n" + "=" * 60)
        print("EXPERIMENT:", name)
        print("=" * 60)

        model = build_model(class_weight)

        start = time.time()

        model.fit(X_train, y_train)

        training_time = time.time() - start

        result = evaluate(
            name,
            model,
            X_val,
            y_val
        )

        result["training_seconds"] = round(
            training_time, 2
        )

        results.append(result)

        joblib.dump(
            {
                "pipeline": model,
                "feature_names": list(X.columns),
                "target": TARGET,
                "model_type": "multiclass_experiment",
                "experiment": name
            },
            MODEL_DIR / f"{name}_model.joblib",
            compress=3
        )

        with open(
            REPORT_DIR / f"{name}_report.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(result, file, indent=4)

        print("Model saved successfully.")

    comparison = pd.DataFrame([
        {
            "experiment": r["experiment"],
            "accuracy": r["accuracy"],
            "macro_precision": r["macro_precision"],
            "macro_recall": r["macro_recall"],
            "macro_f1": r["macro_f1"],
            "training_seconds": r["training_seconds"]
        }
        for r in results
    ])

    comparison.to_csv(
        REPORT_DIR / "experiment_comparison.csv",
        index=False
    )

    # Select based on macro F1, not accuracy.
    best = max(
        results,
        key=lambda r: r["macro_f1"]
    )

    print("\n" + "=" * 60)
    print("EXPERIMENTS COMPLETED")
    print("=" * 60)

    print("\nComparison:")
    print(comparison.to_string(index=False))

    print("\nBest validation experiment:", best["experiment"])
    print("Best macro F1:", best["macro_f1"])

    print("\nOriginal models have not been modified.")
    print("Final test dataset has not been used.")


if __name__ == "__main__":
    main()
