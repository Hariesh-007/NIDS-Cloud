
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

REPORT_DIR = Path("data/reports")
OUTPUT_DIR = REPORT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def plot_confusion_matrix(model_name):

    file = REPORT_DIR / f"{model_name}_confusion_matrix.csv"

    matrix = pd.read_csv(file, index_col=0)

    plt.figure(figsize=(13, 10))

    sns.heatmap(
        matrix,
        cmap="Blues",
        annot=False,
        fmt="d",
        linewidths=0.2
    )

    plt.title(f"{model_name.title()} Model Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{model_name}_confusion_matrix.png",
        dpi=300
    )

    plt.close()


def plot_classification_report(model_name):

    file = REPORT_DIR / f"{model_name}_classification_report.csv"

    report = pd.read_csv(file, index_col=0)

    report = report.drop(
        index=["accuracy", "macro avg", "weighted avg"],
        errors="ignore"
    )

    metrics = report[["precision", "recall", "f1-score"]]

    plt.figure(figsize=(12, 7))

    metrics.plot(
        kind="bar",
        figsize=(13, 7),
        width=0.8
    )

    plt.title(f"{model_name.title()} Per-Class Performance")
    plt.ylabel("Score")
    plt.xlabel("Traffic Category")

    plt.ylim(0, 1.05)
    plt.xticks(rotation=45, ha="right")

    plt.legend(loc="lower right")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{model_name}_class_performance.png",
        dpi=300
    )

    plt.close()


def main():

    for name in ["binary", "multiclass"]:

        plot_confusion_matrix(name)
        plot_classification_report(name)

    print("Evaluation visualizations completed.")
    print("Saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
