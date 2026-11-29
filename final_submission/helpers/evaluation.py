"""Shared metrics, figure exports, report tables, and execution metadata."""

from dataclasses import dataclass
from pathlib import Path
import json
import platform
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from IPython.display import display
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from threadpoolctl import threadpool_info

METRICS = ["AP", "ROC_AUC", "Accuracy", "Precision", "Recall", "F1", "TN", "FP", "FN", "TP"]
TIMINGS = [
    "detector_preprocessing_seconds",
    "detector_fit_seconds",
    "MI_seconds",
    "preprocessing_seconds",
    "fit_seconds",
    "predict_seconds",
]
WARNING_COLUMNS = ["condition", "fold", "phase", "model", "category", "message"]


@dataclass
class OutputPaths:
    """Create and expose data and output paths under the notebook folder."""

    root: Path

    def __post_init__(self):
        """Resolve root and create the two output directories."""
        self.root = Path(self.root).resolve()
        self.results_dir = self.root / "outputs" / "results"
        self.figures_dir = self.root / "outputs" / "figures"
        self.data_path = self.root / "data" / "processed" / "census_income_adults.csv"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)


def classification_metrics(y_true, probability):
    """Return classification metrics for probabilities using threshold 0.5."""
    predicted = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "AP": average_precision_score(y_true, probability),
        "ROC_AUC": roc_auc_score(y_true, probability),
        "Accuracy": accuracy_score(y_true, predicted),
        "Precision": precision_score(y_true, predicted, zero_division=0),
        "Recall": recall_score(y_true, predicted, zero_division=0),
        "F1": f1_score(y_true, predicted, zero_division=0),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


def save_figure(figure, filename, figures_dir):
    """Save a Matplotlib figure as a 220 dpi PNG in figures_dir."""
    figure.savefig(Path(figures_dir) / filename, dpi=220, bbox_inches="tight")


def show_and_save(stage, index, figures_dir):
    """Save open figures with their existing export names and display them."""
    for number in plt.get_fignums():
        save_figure(plt.figure(number), f"{stage}_{index}_{number}.png", figures_dir)
    plt.show()


class ReportBuilder:
    """Collect computed report values using the seven-column report schema."""

    def __init__(self):
        """Initialize an empty collection of report rows."""
        self.rows = []

    def number(self, section, item, model, condition, metric, value, source):
        """Append one scalar or parameter dictionary with its calculation source."""
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(value, sort_keys=True)
        self.rows.append(
            {
                "section": section,
                "item": item,
                "model": model,
                "condition": str(condition),
                "metric": metric,
                "value": str(value),
                "source": source,
            }
        )

    def frame(
        self, frame, section, value_columns, condition_columns=(), model_column="model", source=""
    ):
        """Append selected DataFrame values with model and condition identifiers."""
        for _, row in frame.iterrows():
            condition = "; ".join(f"{key}={row[key]}" for key in condition_columns)
            model = row[model_column] if model_column in frame.columns else ""
            for metric in value_columns:
                self.number(section, metric, model, condition, metric, row[metric], source)


def finish(notebook_number, report_builder, notebook_started, paths):
    """Write and display report values and record total time and package versions."""
    assert report_builder.rows
    report = pd.DataFrame(report_builder.rows)
    report.to_csv(paths.results_dir / f"report_numbers_{notebook_number}.csv", index=False)
    with pd.option_context("display.max_rows", None, "display.max_colwidth", None):
        display(report)
    assert all(item["num_threads"] == 1 for item in threadpool_info())
    elapsed = time.perf_counter() - notebook_started
    pd.DataFrame(
        [
            {
                "notebook": notebook_number,
                "total_seconds": elapsed,
                "python": platform.python_version(),
                "sklearn": sklearn.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "native_threads": 1,
                "report_rows": len(report),
            }
        ]
    ).to_csv(paths.results_dir / f"execution_{notebook_number}.csv", index=False)
    print("Final checks passed.")
    print(f"Report-number rows: {len(report)}")
    print(f"Total execution time: {elapsed:.2f} seconds")
    return report
