
from pathlib import Path
import json
import time

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

MODEL_DIR = Path("backend/models")
DATA_DIR = Path("data/processed/splits")
REPORT_DIR = Path("data/reports")

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model(name, test_file, target):

    print("\n" + "=" * 65)
    print(f"EVALUATING {name.upper()} MODEL")
    print("=" * 65)

    model_path = MODEL_DIR / f"{name}_model.joblib"
    test_path = DATA_DIR / test_file

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    if not test_path.exists():
        raise FileNotFoundError(test_path)

    # Load trained pipeline.
    bundle = joblib.load(model_path)
    model = bundle["pipeline"]
    expected_features = bundle["feature_names"]

    # Load unseen test records.
    df = pd.read_csv(test_path, low_memory=False)

    if target not in df.columns:
        raise ValueError(f"Missing target: {target}")

    if list(df.drop(columns=[target]).columns) != expected_features:
        raise ValueError("Test feature order does not match model.")

    X_test = df[expected_features].apply(
        pd.to_numeric,
        errors="coerce"
    )

    X_test = X_test.replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    y_test = df[target]

    print("Test records:", f"{len(X_test):,}")
    print("Features:", len(expected_features))

    # Generate predictions.
    start = time.time()
    y_pred = model.predict(X_test)
    prediction_time = time.time() - start

    # Calculate metrics.
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=model.named_steps[
            "classifier"
        ].classes_
    )

    class_labels = [
        str(x)
        for x in model.named_steps[
            "classifier"
        ].classes_
    ]

    # Save confusion matrix.
    matrix_df = pd.DataFrame(
        matrix,
        index=class_labels,
        columns=class_labels
    )

    matrix_df.to_csv(
        REPORT_DIR / f"{name}_confusion_matrix.csv"
    )

    # Save detailed classification report.
    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        REPORT_DIR / f"{name}_classification_report.csv"
    )

    results = {
        "model": name,
        "test_records": len(X_test),
        "feature_count": len(expected_features),
        "accuracy": float(accuracy),
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "weighted_f1_score": float(f1),
        "prediction_time_seconds": round(
            prediction_time, 2
        ),
        "classification_report": report
    }

    with open(
        REPORT_DIR / f"{name}_evaluation.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    print("\nEVALUATION RESULTS")

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print(
        "\nPrediction time:",
        round(prediction_time, 2),
        "seconds"
    )

    print("\nPER-CLASS PERFORMANCE")

    print(
        report_df.to_string()
    )

    print("\nConfusion matrix:")
    print(matrix_df.to_string())

    print("\nReports saved successfully.")

    return results


def main():

    binary_results = evaluate_model(
        name="binary",
        test_file="binary_test.csv",
        target="BinaryLabel"
    )

    multiclass_results = evaluate_model(
        name="multiclass",
        test_file="multiclass_test.csv",
        target="Label"
    )

    combined_results = {
        "binary": binary_results,
        "multiclass": multiclass_results
    }

    with open(
        REPORT_DIR / "final_evaluation.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(combined_results, file, indent=4)

    print("\n" + "=" * 65)
    print("BOTH MODELS EVALUATED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
