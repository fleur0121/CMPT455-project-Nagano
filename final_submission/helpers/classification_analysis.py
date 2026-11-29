"""Classification figures, timing summaries, MI stability, and report assembly."""

from itertools import combinations
import json
import platform
from time import perf_counter
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
import sklearn
from IPython.display import display
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from .data import load_training_data
from .evaluation import (
    METRICS,
    ReportBuilder,
    classification_metrics,
    save_figure,
    show_and_save,
)
from .models import FEATURE_COUNTS, MODEL_SPECS
from .unsupervised import run_outlier_cv, summarize_outlier_results


def plot_initial_results(study):
    """Input: initial CV study. Return: None; save AP, fit-time and prediction-time panels."""
    summary = study.summary
    prefix = "lr" if study.records_diagnostics else "rf"
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for model_name, group in summary.groupby("model"):
        group = group.sort_values("k")
        axes[0].errorbar(
            group["k"],
            group["AP_mean"],
            yerr=group["AP_sd"],
            marker="o",
            capsize=3,
            label=model_name,
        )
        axes[1].plot(group["k"], group["fit_seconds_mean"], marker="o", label=model_name)
        axes[2].plot(group["k"], group["predict_seconds_mean"], marker="o", label=model_name)
    axes[0].set(title="AP by feature count", xlabel="features kept", ylabel="mean AP ± SD")
    axes[1].set(title="Fit time by feature count", xlabel="features kept", ylabel="seconds")
    axes[2].set(title="Prediction time by feature count", xlabel="features kept", ylabel="seconds")
    for ax in axes:
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    show_and_save(prefix, 8, study.paths.figures_dir)


def plot_test_results(study):
    """Input: evaluated study. Return: None; save confusion matrices and ROC curves."""
    final_predictions, y_test = study.final_predictions, study.y_test
    if study.records_diagnostics:
        for model_name in study.model_names:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
            if model_name not in final_predictions:
                for ax in axes:
                    ax.text(0.5, 0.5, f"{model_name}: prediction incomplete", ha="center")
                    ax.set_axis_off()
                show_and_save("lr", 14, study.paths.figures_dir)
                continue
            probability, predicted = final_predictions[model_name]
            ConfusionMatrixDisplay.from_predictions(
                y_test,
                predicted,
                labels=[0, 1],
                display_labels=["<=50K", ">50K"],
                cmap="Blues",
                values_format="d",
                ax=axes[0],
            )
            axes[0].set_title(f"{model_name}: test confusion matrix (threshold=0.5)")
            RocCurveDisplay.from_predictions(y_test, probability, name=model_name, ax=axes[1])
            axes[1].plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
            axes[1].set_title(f"{model_name}: held-out ROC curve")
            axes[1].set_xlabel("False Positive Rate")
            axes[1].set_ylabel("True Positive Rate")
            fig.tight_layout()
            show_and_save("lr", 14, study.paths.figures_dir)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        for row, model_name in enumerate(study.model_names):
            probability, predicted = final_predictions[model_name]
            ConfusionMatrixDisplay.from_predictions(
                y_test,
                predicted,
                labels=[0, 1],
                display_labels=["<=50K", ">50K"],
                cmap="Blues",
                values_format="d",
                ax=axes[row, 0],
            )
            axes[row, 0].set_title(f"{model_name}: held-out confusion matrix (threshold=0.5)")
            RocCurveDisplay.from_predictions(y_test, probability, name=model_name, ax=axes[row, 1])
            axes[row, 1].plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
            axes[row, 1].set_title(f"{model_name}: held-out ROC curve")
            axes[row, 1].set_xlabel("False Positive Rate")
            axes[row, 1].set_ylabel("True Positive Rate")
        fig.tight_layout()
        show_and_save("rf", 14, study.paths.figures_dir)


def initial_time_summary(rf, lr, paths):
    """Input: both initial CV studies and output paths. Return: combined CV and timing tables."""
    TIME_COLUMNS = [
        "MI_seconds_mean",
        "preprocessing_seconds_mean",
        "fit_seconds_mean",
        "predict_seconds_mean",
    ]
    initial_cv = pd.concat([rf.summary, lr.summary], ignore_index=True)
    initial_times = initial_cv[["model", "k"] + TIME_COLUMNS].copy()
    initial_times["total_with_MI_seconds_mean"] = initial_times[TIME_COLUMNS].sum(axis=1)
    initial_times["total_without_MI_seconds_mean"] = initial_times[TIME_COLUMNS[1:]].sum(axis=1)
    baseline = (
        initial_times.loc[initial_times.k == 33].set_index("model").total_with_MI_seconds_mean
    )
    initial_times["relative_to_k33"] = (
        initial_times.total_with_MI_seconds_mean / initial_times.model.map(baseline)
    )
    initial_times["relative_without_MI_to_k33"] = (
        initial_times.total_without_MI_seconds_mean / initial_times.model.map(baseline)
    )
    initial_times.to_csv(paths.results_dir / "summary_initial_cv_times.csv", index=False)
    display(initial_times.round(6))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, model in zip(axes.flat, MODEL_SPECS):
        group = initial_times.loc[initial_times.model == model]
        ax.plot(group.k, group.total_with_MI_seconds_mean, "o-", label="including MI")
        ax.plot(group.k, group.total_without_MI_seconds_mean, "s-", label="excluding MI")
        ax.set(title=model, xlabel="features", ylabel="seconds per fold", xticks=FEATURE_COUNTS)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    save_figure(fig, "classification_total_times.png", paths.figures_dir)
    plt.show()
    assert len(initial_times) == 28
    return initial_cv, initial_times


def no_removal_timing(paths):
    """Input: output paths. Return: two fresh no-removal CV timing comparisons; save their table."""
    timing_data = load_training_data(paths.root)
    timing_repeat_folds = []
    for repetition in [1, 2]:
        print(f"No-removal timing repetition {repetition}/2", flush=True)
        timing_run = run_outlier_cv(timing_data, None, None, "No removal")
        assert timing_run["warnings"].empty
        timing_repeat_folds.append(timing_run["folds"].assign(repetition=repetition))
    timing_fields = ["model", "fit_seconds_mean", "predict_seconds_mean"]
    first, second = [summarize_outlier_results(frame) for frame in timing_repeat_folds]
    timing_variation = first[timing_fields].merge(
        second[timing_fields], on="model", suffixes=("_repeat1", "_repeat2"), validate="one_to_one"
    )
    for metric in ["fit", "predict"]:
        timing_variation[f"{metric}_difference_pct_vs_repeat1"] = (
            timing_variation[f"{metric}_seconds_mean_repeat2"]
            / timing_variation[f"{metric}_seconds_mean_repeat1"]
            - 1
        ) * 100
    timing_variation.to_csv(paths.results_dir / "summary_no_removal_timing.csv", index=False)
    display(timing_variation.round(6))
    return timing_variation


def mi_stability(fold_results, full_mi, paths):
    """Input: LR initial fold selections, full-training MI ranking and paths. Return: stability tables and sets."""
    saved_folds = fold_results.copy()
    selections = saved_folds.loc[
        saved_folds.model == "Logistic Regression", ["fold", "k", "selected_features"]
    ].copy()
    selected_sets = {}
    for row in selections.itertuples():
        features = json.loads(row.selected_features)
        assert len(features) == row.k and len(set(features)) == row.k
        selected_sets[row.fold, row.k] = set(features)
    assert len(selected_sets) == 35
    full_mi = full_mi.copy()
    all_features = full_mi.feature.tolist()
    assert len(all_features) == 33 and len(set(all_features)) == 33
    stability_rows = []
    frequency = pd.DataFrame(index=pd.Index(all_features, name="feature"))
    for k in FEATURE_COUNTS:
        sets = [selected_sets[fold, k] for fold in range(1, 6)]
        intersection, union = (set.intersection(*sets), set.union(*sets))
        stability_rows.append(
            {
                "k": k,
                "all_five_count": len(intersection),
                "any_fold_count": len(union),
                "all_five_features": json.dumps(sorted(intersection)),
                "any_fold_features": json.dumps(sorted(union)),
            }
        )
        frequency[f"k_{k}"] = [
            sum((feature in values for values in sets)) for feature in all_features
        ]
    stability = pd.DataFrame(stability_rows)
    selections.sort_values(["k", "fold"]).to_csv(
        paths.results_dir / "summary_feature_selections.csv", index=False
    )
    stability.to_csv(paths.results_dir / "summary_mi_stability.csv", index=False)
    frequency.to_csv(paths.results_dir / "summary_mi_selection_frequency.csv")
    display(stability[["k", "all_five_count", "any_fold_count"]])
    with pd.option_context("display.max_rows", None):
        display(frequency)
    stable17 = set.intersection(*(selected_sets[fold, 17] for fold in range(1, 6)))
    full_top17 = set(full_mi.feature.head(17))
    comparison17 = pd.DataFrame(
        {
            "feature": all_features,
            "full_training_MI_rank": range(1, 34),
            "folds_selected_at_k17": frequency["k_17"].to_numpy(),
            "all_five_at_k17": [feature in stable17 for feature in all_features],
            "full_training_top17": [feature in full_top17 for feature in all_features],
        }
    )
    comparison17.to_csv(paths.results_dir / "summary_mi_k17_vs_full_training.csv", index=False)
    display(comparison17.loc[comparison17.all_five_at_k17])
    print("Shared stable/full-training top-17 features:", len(stable17 & full_top17))
    print("Stable-only features:", sorted(stable17 - full_top17))
    print("Full-training-top-17-only features:", sorted(full_top17 - stable17))
    jaccard_rows = []
    for k in [5, 17]:
        for a, b in combinations(range(1, 6), 2):
            left, right = (selected_sets[a, k], selected_sets[b, k])
            overlap, union = (len(left & right), len(left | right))
            jaccard_rows.append(
                {
                    "k": k,
                    "fold_a": a,
                    "fold_b": b,
                    "intersection_count": overlap,
                    "union_count": union,
                    "Jaccard": overlap / union,
                }
            )
    jaccard_pairs = pd.DataFrame(jaccard_rows)
    jaccard_summary = (
        jaccard_pairs.groupby("k")
        .agg(
            pair_count=("Jaccard", "size"),
            Jaccard_mean=("Jaccard", "mean"),
            Jaccard_min=("Jaccard", "min"),
            Jaccard_max=("Jaccard", "max"),
        )
        .reset_index()
    )
    jaccard_pairs.to_csv(paths.results_dir / "summary_mi_jaccard_pairs.csv", index=False)
    jaccard_summary.to_csv(paths.results_dir / "summary_mi_jaccard_summary.csv", index=False)
    display(jaccard_pairs.round(6))
    display(jaccard_summary.round(6))
    full_mi.to_csv(paths.results_dir / "lr_final_mi.csv", index=False)
    return SimpleNamespace(
        selections=selections,
        selected_sets=selected_sets,
        full_mi=full_mi,
        stability=stability,
        frequency=frequency,
        comparison17=comparison17,
        stable17=stable17,
        full_top17=full_top17,
        jaccard_pairs=jaccard_pairs,
        jaccard_summary=jaccard_summary,
    )


def plot_training_size_ratio(ratio, paths):
    """Input: paired training-size ratio summary and paths. Return: None; save the time-ratio figure."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for model in MODEL_SPECS:
        group = ratio.loc[ratio.model == model].sort_values("N")
        mean = group.total_ratio_mean.to_numpy()
        ax.errorbar(
            group.N,
            mean,
            yerr=[mean - group.total_ratio_min.to_numpy(), group.total_ratio_max.to_numpy() - mean],
            marker="o",
            capsize=4,
            label=model,
        )
    ax.axhline(1, color="black", linestyle="--", linewidth=1)
    ax.set(xscale="log", xlabel="training rows", ylabel="total time: 17 / 33")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_figure(fig, "fig1_time_ratio.png", paths.figures_dir)
    plt.show()


def report_roc_confusion(rf, lr, paths):
    """Input: evaluated studies and paths. Return: test metrics; save combined ROC/confusion figure and CSV."""
    fig = plt.figure(figsize=(14, 8))
    grid = GridSpec(2, 4, figure=fig, width_ratios=[1.1, 1.1, 1, 1], hspace=0.6, wspace=0.6)
    roc_ax = fig.add_subplot(grid[:, :2])
    test_rows = []
    for index, model in enumerate(MODEL_SPECS):
        study = rf if model in rf.model_names else lr
        probability, predicted = study.final_predictions[model]
        truth = study.y_test
        fpr, tpr, _ = roc_curve(truth, probability)
        auc = roc_auc_score(truth, probability)
        roc_ax.plot(fpr, tpr, label=f"{model} (AUC {auc:.4f})")
        ax = fig.add_subplot(grid[index // 2, 2 + index % 2])
        matrix = confusion_matrix(truth, predicted, labels=[0, 1])
        ConfusionMatrixDisplay(matrix, display_labels=[0, 1]).plot(
            ax=ax, colorbar=False, values_format="d"
        )
        ax.set_title(model)
        test_rows.append({"model": model, **classification_metrics(truth, probability)})
    roc_ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    roc_ax.set(xlabel="false positive rate", ylabel="true positive rate", title="Test ROC")
    roc_ax.legend(loc="lower right")
    roc_ax.grid(alpha=0.3)
    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.08, top=0.94)
    save_figure(fig, "fig2_roc_confusion.png", paths.figures_dir)
    plt.show()
    all_test_metrics = pd.DataFrame(test_rows)
    all_test_metrics.to_csv(paths.results_dir / "classification_test_metrics.csv", index=False)

    return all_test_metrics


def build_classification_report(
    rf, lr, initial_cv, initial_times, stability, size, all_test_metrics
):
    """Input: completed classification and size analyses. Return: the 173-row report builder."""
    report = ReportBuilder()
    for study in (rf, lr):
        for _, row in study.best_tuning.iterrows():
            report.number(
                "classification",
                "selected features",
                row.model,
                "best CV",
                "k",
                int(row.k),
                "initial CV AP selection",
            )
            report.number(
                "classification",
                "best parameters",
                row.model,
                "best CV",
                "params",
                row.params,
                "grid search",
            )
        initial_chosen = study.summary.loc[
            study.summary.apply(lambda r: r.k == study.chosen_k[r.model], axis=1)
        ]
        report.frame(
            initial_chosen,
            "classification initial",
            ["AP_mean", "F1_mean"],
            ["k"],
            source="initial five-fold CV",
        )
        report.frame(
            study.best_tuning,
            "classification tuned",
            ["AP_mean", "F1_mean"],
            ["k"],
            source="grid search five-fold CV",
        )
        report.frame(
            study.test_summary,
            "test timing",
            ["MI_seconds", "preprocessing_seconds", "fit_seconds", "predict_seconds"],
            ["k"],
            source="full-training refit and one test prediction",
        )
    report.frame(all_test_metrics, "test", METRICS, source="one stored test prediction per model")
    selected_cv = initial_cv.loc[initial_cv.k.isin([17, 33])].merge(
        initial_times[["model", "k", "total_with_MI_seconds_mean"]],
        on=["model", "k"],
        validate="one_to_one",
    )
    report.frame(
        selected_cv,
        "initial CV",
        ["AP_mean", "total_with_MI_seconds_mean"],
        ["k"],
        source="initial five-fold CV",
    )
    report.frame(
        stability.jaccard_summary,
        "MI stability",
        ["Jaccard_mean"],
        ["k"],
        source="pairwise fold feature sets",
    )
    report.frame(
        size.ratio,
        "training size",
        ["total_ratio_mean", "total_ratio_min", "total_ratio_max"],
        ["N"],
        source="paired seed ratios including MI",
    )
    report.frame(
        size.mi_summary,
        "training size MI",
        ["MI_seconds_mean", "MI_seconds_min", "MI_seconds_max"],
        ["N"],
        source="one MI calculation per sample",
    )

    assert len(report.rows) == 173
    return report


def export_lr_execution(study):
    """Input: completed LR/k-NN study. Return: execution metadata; save diagnostics and print iteration summary."""
    data = study.data
    assert len(data.X_dev) == 30000
    assert data.X.shape[1] == 33
    assert len(data.folds) == 5
    pd.DataFrame(study.warning_rows, columns=["context", "category", "message", "max_iter"]).to_csv(
        study.paths.results_dir / "lr_knn_warnings.csv", index=False
    )
    pd.DataFrame(study.fit_attempt_rows).to_csv(
        study.paths.results_dir / "lr_knn_fit_attempts.csv", index=False
    )
    attempts = pd.DataFrame(study.fit_attempt_rows)
    print("LR iteration limits used:", sorted(attempts["max_iter"].dropna().unique().astype(int)))
    display(
        attempts.groupby(["model", "max_iter"], dropna=False)
        .agg(attempts=("seconds", "size"), convergence_warnings=("convergence_warning", "sum"))
        .reset_index()
    )
    total_seconds = perf_counter() - study.started
    execution_record = pd.DataFrame(
        [
            {
                "total_seconds": total_seconds,
                "warnings": len(study.warning_rows),
                "python": platform.python_version(),
                "sklearn": sklearn.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "n_jobs": 1,
                "completed_test_models": int(study.test_summary["status"].eq("complete").sum()),
            }
        ]
    )
    execution_record.to_csv(study.paths.results_dir / "lr_knn_execution.csv", index=False)
    display(execution_record)
    print("Final checks passed.")
    print(f"Total execution time: {total_seconds:.2f} seconds")
    return execution_record
