"""Task-oriented clustering analysis, exports, plots, and report collection."""

from types import SimpleNamespace
import json
import platform
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from IPython.display import display
from scipy.cluster.hierarchy import cut_tree, linkage
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_info

from .data import load_training_data, clustering_sample
from .features import NUMERIC_COLUMNS, rank_features_by_mi
from .models import MODEL_SPECS
from .evaluation import METRICS, WARNING_COLUMNS, save_figure, show_and_save
from .unsupervised import (
    prepare_clustering,
    cluster_profiles,
    evaluate_clustering,
    best_cluster_counts,
    pca_projection,
    run_outlier_cv,
    summarize_outlier_results,
    paired_outlier_differences,
    make_kmeans,
    make_lof,
    make_iforest,
    plot_clusters,
)


def start_kmeans(paths):
    """Input: paths. Return: km; start kmeans."""
    km = SimpleNamespace()
    km.started = time.perf_counter()
    km.data = load_training_data(paths.root)
    print(
        f"Training rows: {len(km.data.X_train):,}; CV sample: {len(km.data.X_dev):,}; folds: {len(km.data.folds)}"
    )
    return km


def prepare_kmeans(km, paths):
    """Input: km, paths. Return: km; prepare kmeans."""
    km.X, km.y = clustering_sample(km.data.X_dev, km.data.y_dev)
    preprocessor, km.encoded, preprocessing_seconds = prepare_clustering(km.X)
    km.sample_info = pd.DataFrame(
        [
            {
                "dev_rows": len(km.data.X_dev),
                "cluster_rows": len(km.X),
                "original_features": km.X.shape[1],
                "encoded_features": km.encoded.shape[1],
                "dev_high_income_rate": km.data.y_dev.mean(),
                "sample_high_income_rate": km.y.mean(),
                "rate_tolerance": 1 / len(km.X),
                "preprocessing_seconds": preprocessing_seconds,
            }
        ]
    )
    km.sample_info.to_csv(paths.results_dir / "kmeans_sample_info.csv", index=False)
    display(km.sample_info)
    return km


def score_kmeans(km, paths):
    """Input: km, paths. Return: km; score kmeans."""
    km.k_values = list(range(2, 11))
    km.scores, km.profiles, km.assignments = evaluate_clustering(
        km.encoded, km.y, make_kmeans, km.k_values
    )
    km.best_k = best_cluster_counts(km.scores)
    km.scores.to_csv(paths.results_dir / "kmeans_scores.csv", index=False)
    km.best_k.to_csv(paths.results_dir / "kmeans_best_k.csv", index=False)
    km.profiles.to_csv(paths.results_dir / "kmeans_cluster_profiles.csv", index=False)
    km.membership = pd.DataFrame({"row_index": km.X.index})
    for k in km.k_values:
        km.membership[f"cluster_k_{k}"] = km.assignments[k]
    km.membership.to_csv(paths.results_dir / "kmeans_assignments.csv", index=False)
    display(km.scores.round(6))
    display(km.best_k)
    return km


def plot_kmeans_scores(km, paths):
    """Input: km, paths. Return: None; plot kmeans scores."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric in zip(axes, ["Silhouette", "Calinski_Harabasz", "Davies_Bouldin"]):
        ax.plot(km.scores["k"], km.scores[metric], marker="o")
        ax.set(title=metric.replace("_", " "), xlabel="number of clusters", ylabel=metric)
        ax.set_xticks(km.k_values)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    show_and_save("km", 8, paths.figures_dir)
    with pd.option_context("display.max_rows", None):
        display(km.profiles.round(6))


def project_kmeans(km, paths):
    """Input: km, paths. Return: km; project kmeans."""
    km.coordinates, pca = pca_projection(km.encoded)
    pd.DataFrame(
        {"component": [1, 2], "explained_variance_ratio": pca.explained_variance_ratio_}
    ).to_csv(paths.results_dir / "kmeans_pca_variance.csv", index=False)
    silhouette_k = int(km.best_k.loc[km.best_k.metric == "Silhouette", "k"].iloc[0])
    plot_clusters(
        km.coordinates,
        km.assignments,
        silhouette_k,
        f"K-Means: k={silhouette_k}; PCA visualization only",
        paths.figures_dir,
    )
    return km


def plot_common_kmeans(km, paths):
    """Input: km, paths. Return: km; plot common kmeans."""
    km.common_k = 4
    assert km.common_k in km.k_values
    display(km.profiles.loc[km.profiles.k == km.common_k].round(6))
    plot_clusters(
        km.coordinates,
        km.assignments,
        km.common_k,
        f"K-Means: common k={km.common_k}; PCA visualization only",
        paths.figures_dir,
    )
    return km


def finish_kmeans(km, paths):
    """Input: km, paths. Return: None; finish kmeans."""
    assert len(km.data.X_dev) == 30000 and len(km.data.folds) == 5
    assert km.X.shape == (10000, 33)
    assert np.isclose(km.y.mean(), km.data.y_dev.mean(), atol=1 / 10000, rtol=0)
    assert km.scores.k.tolist() == list(range(2, 11)) and len(km.scores) == 9
    assert np.isfinite(km.scores[["Silhouette", "Calinski_Harabasz", "Davies_Bouldin"]]).all().all()
    assert len(km.profiles) == sum(km.k_values)
    assert km.profiles.groupby("k")["count"].sum().eq(10000).all()
    assert all((len(np.unique(km.assignments[k])) == k for k in km.k_values))
    assert set(km.X.index).issubset(set(km.data.X_dev.index))
    assert all((item["num_threads"] == 1 for item in threadpool_info()))
    assert km.common_k is None or km.common_k in km.k_values
    total_seconds = time.perf_counter() - km.started
    pd.DataFrame(
        [
            {
                "total_seconds": total_seconds,
                "python": platform.python_version(),
                "sklearn": sklearn.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "native_threads": 1,
            }
        ]
    ).to_csv(paths.results_dir / "kmeans_execution.csv", index=False)
    print("Final checks passed.")
    print(f"Total execution time: {total_seconds:.2f} seconds")


def start_ward(paths):
    """Input: paths. Return: ward; start ward."""
    ward = SimpleNamespace()
    ward.started = time.perf_counter()
    ward.data = load_training_data(paths.root)
    print(
        f"Training rows: {len(ward.data.X_train):,}; CV sample: {len(ward.data.X_dev):,}; folds: {len(ward.data.folds)}"
    )
    return ward


def prepare_ward(ward, paths):
    """Input: ward, paths. Return: ward; prepare ward."""
    ward.X, ward.y = clustering_sample(ward.data.X_dev, ward.data.y_dev)
    preprocessor, ward.encoded, preprocessing_seconds = prepare_clustering(ward.X)
    ward.sample_info = pd.DataFrame(
        [
            {
                "dev_rows": len(ward.data.X_dev),
                "cluster_rows": len(ward.X),
                "original_features": ward.X.shape[1],
                "encoded_features": ward.encoded.shape[1],
                "dev_high_income_rate": ward.data.y_dev.mean(),
                "sample_high_income_rate": ward.y.mean(),
                "rate_tolerance": 1 / len(ward.X),
                "preprocessing_seconds": preprocessing_seconds,
            }
        ]
    )
    ward.sample_info.to_csv(paths.results_dir / "ward_sample_info.csv", index=False)
    display(ward.sample_info)
    return ward


def score_ward(km, ward, paths):
    """Input: km, ward, paths. Return: ward; score ward."""
    ward.k_values = list(range(2, 11))
    ward.kmeans_scores = km.scores.copy()
    ward.kmeans_assignments = km.membership.copy()
    ward.kmeans_sample_info = km.sample_info.copy()
    assert ward.kmeans_scores["k"].tolist() == ward.k_values
    assert len(ward.kmeans_assignments) == len(ward.X)
    assert np.array_equal(ward.kmeans_assignments["row_index"].to_numpy(), ward.X.index.to_numpy())
    assert int(ward.kmeans_sample_info.loc[0, "cluster_rows"]) == len(ward.X)
    assert int(ward.kmeans_sample_info.loc[0, "original_features"]) == 33
    linkage_started = time.perf_counter()
    tree = linkage(ward.encoded, method="ward", metric="euclidean")
    ward.linkage_seconds = time.perf_counter() - linkage_started
    label_matrix = cut_tree(tree, n_clusters=ward.k_values)
    rows = []
    profiles = []
    ward.assignments = {}
    for column, k in enumerate(ward.k_values):
        labels = label_matrix[:, column].astype(int)
        assert len(np.unique(labels)) == k
        metric_times = {}
        started = time.perf_counter()
        silhouette = silhouette_score(ward.encoded, labels)
        metric_times["Silhouette_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        calinski_harabasz = calinski_harabasz_score(ward.encoded, labels)
        metric_times["Calinski_Harabasz_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        davies_bouldin = davies_bouldin_score(ward.encoded, labels)
        metric_times["Davies_Bouldin_seconds"] = time.perf_counter() - started
        rows.append(
            {
                "k": k,
                "Silhouette": silhouette,
                "Calinski_Harabasz": calinski_harabasz,
                "Davies_Bouldin": davies_bouldin,
                "linkage_fit_seconds": ward.linkage_seconds,
                "metrics_seconds": sum(metric_times.values()),
                **metric_times,
            }
        )
        ward.assignments[k] = labels
        profiles.append(cluster_profiles(labels, ward.y, k))
        print(f"Completed Ward k={k}", flush=True)
    ward.scores = pd.DataFrame(rows)
    ward.profiles = pd.concat(profiles, ignore_index=True)
    ward.scores.to_csv(paths.results_dir / "ward_scores.csv", index=False)
    ward.best_k = best_cluster_counts(ward.scores)
    ward.best_k.to_csv(paths.results_dir / "ward_best_k.csv", index=False)
    ward.profiles.to_csv(paths.results_dir / "ward_cluster_profiles.csv", index=False)
    ward.membership = pd.DataFrame({"row_index": ward.X.index})
    for k in ward.k_values:
        ward.membership[f"ward_cluster_k_{k}"] = ward.assignments[k]
    ward.membership.to_csv(paths.results_dir / "ward_assignments.csv", index=False)
    display(ward.scores.round(6))
    display(ward.best_k)
    return ward


def compare_cluster_scores(ward, paths):
    """Input: ward, paths. Return: ward; compare cluster scores."""
    ward.score_columns = ["Silhouette", "Calinski_Harabasz", "Davies_Bouldin"]
    comparison = pd.concat(
        [ward.kmeans_scores.assign(method="K-Means"), ward.scores.assign(method="Ward")],
        ignore_index=True,
    )
    comparison.to_csv(paths.results_dir / "clustering_score_comparison.csv", index=False)
    best_by_method = pd.concat(
        [
            best_cluster_counts(ward.kmeans_scores).assign(method="K-Means"),
            ward.best_k.assign(method="Ward"),
        ],
        ignore_index=True,
    )[["method", "metric", "direction", "k", "value"]]
    best_by_method.to_csv(paths.results_dir / "clustering_best_k_comparison.csv", index=False)
    silhouette_ranks = {}
    for method, frame in [("K-Means", ward.kmeans_scores), ("Ward", ward.scores)]:
        ordered = frame.sort_values(["Silhouette", "k"], ascending=[False, True])
        silhouette_ranks[method] = dict(zip(ordered["k"].astype(int), range(1, len(ordered) + 1)))
    eligible = [
        k
        for k in ward.k_values
        if silhouette_ranks["K-Means"][k] <= 3 and silhouette_ranks["Ward"][k] <= 3
    ]
    if eligible:
        ward.common_k = min(eligible)
        ward.common_k_reason = "smallest k ranked in the top three by Silhouette for both methods"
    else:
        ward.common_k = min(
            ward.k_values,
            key=lambda k: (silhouette_ranks["K-Means"][k] + silhouette_ranks["Ward"][k], k),
        )
        ward.common_k_reason = (
            "no top-three overlap; smallest k minimizing the sum of Silhouette ranks"
        )
    common_k_record = pd.DataFrame(
        [
            {
                "common_k": ward.common_k,
                "selection_rule": ward.common_k_reason,
                "kmeans_silhouette_rank": silhouette_ranks["K-Means"][ward.common_k],
                "ward_silhouette_rank": silhouette_ranks["Ward"][ward.common_k],
            }
        ]
    )
    common_k_record.to_csv(paths.results_dir / "clustering_common_k.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric in zip(axes, ward.score_columns):
        for method, group in comparison.groupby("method"):
            ax.plot(group["k"], group[metric], marker="o", label=method)
        ax.set(title=metric.replace("_", " "), xlabel="number of clusters", ylabel=metric)
        ax.set_xticks(ward.k_values)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    show_and_save("ward", 8, paths.figures_dir)
    display(best_by_method)
    display(common_k_record)
    return ward


def compare_common_profiles(km, ward, paths):
    """Input: km, ward, paths. Return: ward; compare common profiles."""
    kmeans_profiles = km.profiles.copy()
    ward.common_profiles = pd.concat(
        [
            kmeans_profiles.loc[kmeans_profiles["k"] == ward.common_k].assign(method="K-Means"),
            ward.profiles.loc[ward.profiles["k"] == ward.common_k].assign(method="Ward"),
        ],
        ignore_index=True,
    )[["method", "k", "cluster", "count", "high_income_rate"]]
    ward.common_profiles.to_csv(paths.results_dir / "clustering_common_k_profiles.csv", index=False)
    display(ward.common_profiles.sort_values(["method", "cluster"]).round(6))
    return ward


def plot_common_clusters(ward, paths):
    """Input: ward, paths. Return: ward; plot common clusters."""
    ward.coordinates, pca = pca_projection(ward.encoded)
    pd.DataFrame(
        {"component": [1, 2], "explained_variance_ratio": pca.explained_variance_ratio_}
    ).to_csv(paths.results_dir / "ward_pca_variance.csv", index=False)
    kmeans_common_labels = ward.kmeans_assignments[f"cluster_k_{ward.common_k}"].to_numpy()
    ward_common_labels = ward.assignments[ward.common_k]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, labels, method in zip(
        axes, [kmeans_common_labels, ward_common_labels], ["K-Means", "Ward"]
    ):
        points = ax.scatter(
            ward.coordinates[:, 0], ward.coordinates[:, 1], c=labels, cmap="tab10", s=7, alpha=0.6
        )
        fig.colorbar(points, ax=ax, label="cluster")
        ax.set(
            title=f"{method}: common k={ward.common_k}; PCA visualization only",
            xlabel="PC1",
            ylabel="PC2",
        )
    fig.tight_layout()
    show_and_save("ward", 12, paths.figures_dir)
    return ward


def finish_ward(ward, paths):
    """Input: ward, paths. Return: None; finish ward."""
    assert len(ward.data.X_dev) == 30000 and len(ward.data.folds) == 5
    assert ward.X.shape == (10000, 33)
    assert round(float(ward.y.mean()), 4) == 0.0861
    assert set(ward.X.columns) == set(ward.data.X_dev.columns)
    assert ward.scores["k"].tolist() == ward.k_values and len(ward.scores) == 9
    assert np.isfinite(ward.scores[ward.score_columns]).all().all()
    assert len(ward.profiles) == sum(ward.k_values)
    assert ward.profiles.groupby("k")["count"].sum().eq(10000).all()
    assert all((len(np.unique(ward.assignments[k])) == k for k in ward.k_values))
    assert ward.common_profiles["method"].nunique() == 2
    assert ward.common_profiles.groupby("method")["count"].sum().eq(10000).all()
    assert all((item["num_threads"] == 1 for item in threadpool_info()))
    total_seconds = time.perf_counter() - ward.started
    pd.DataFrame(
        [
            {
                "total_seconds": total_seconds,
                "ward_linkage_seconds": ward.linkage_seconds,
                "python": platform.python_version(),
                "sklearn": sklearn.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "native_threads": 1,
            }
        ]
    ).to_csv(paths.results_dir / "ward_execution.csv", index=False)
    print("Final checks passed.")
    print(f"Ward linkage fit: {ward.linkage_seconds:.2f} seconds")
    print(f"Selected common k: {ward.common_k} ({ward.common_k_reason})")
    print(f"Total execution time: {total_seconds:.2f} seconds")


def start_lof(paths):
    """Input: paths. Return: lof; start lof."""
    lof = SimpleNamespace()
    lof.started = time.perf_counter()
    lof.data = load_training_data(paths.root)
    print(
        f"CV rows: {len(lof.data.X_dev):,}; original features: {lof.data.X_dev.shape[1]}; folds: {len(lof.data.folds)}"
    )
    display(
        pd.DataFrame(
            [
                {"model": name, "k": spec["k"], "params": json.dumps(spec["params"])}
                for name, spec in MODEL_SPECS.items()
            ]
        )
    )
    return lof


def evaluate_lof(lof, paths):
    """Input: lof, paths. Return: lof; evaluate lof."""
    lof.conditions = [("No removal", None), ("LOF 1%", 0.01), ("LOF 5%", 0.05)]
    lof.runs = {}
    for condition, contamination in lof.conditions:
        print(f"Running {condition}", flush=True)
        lof.runs[condition] = run_outlier_cv(lof.data, make_lof, contamination, condition)
        lof.fold_results = pd.concat([run["folds"] for run in lof.runs.values()], ignore_index=True)
        lof.removals = pd.concat([run["removals"] for run in lof.runs.values()], ignore_index=True)
        diagnostic_frames = [
            run["warnings"] for run in lof.runs.values() if not run["warnings"].empty
        ]
        lof.diagnostics = (
            pd.concat(diagnostic_frames, ignore_index=True)
            if diagnostic_frames
            else pd.DataFrame(columns=WARNING_COLUMNS)
        )
        lof.fold_results.to_csv(paths.results_dir / "lof_cv_folds.csv", index=False)
        lof.removals.to_csv(paths.results_dir / "lof_removals.csv", index=False)
        lof.diagnostics.to_csv(paths.results_dir / "lof_fit_diagnostics.csv", index=False)
    lof.money = pd.concat(
        [run["money"] for run in lof.runs.values() if not run["money"].empty], ignore_index=True
    )
    lof.members = pd.concat(
        [run["members"] for run in lof.runs.values() if not run["members"].empty], ignore_index=True
    )
    lof.money.to_csv(paths.results_dir / "lof_money_statistics.csv", index=False)
    lof.members.to_csv(paths.results_dir / "lof_removed_rows.csv", index=False)
    print(f"Captured fit diagnostics: {len(lof.diagnostics)}")
    if not lof.diagnostics.empty:
        display(
            lof.diagnostics.groupby(["condition", "phase", "category"])
            .size()
            .rename("count")
            .reset_index()
        )
    return lof


def summarize_lof(lof, paths):
    """Input: lof, paths. Return: lof; summarize lof."""
    lof.summary = summarize_outlier_results(lof.fold_results)
    lof.paired_folds, lof.paired_summary = paired_outlier_differences(lof.fold_results)
    lof.summary.to_csv(paths.results_dir / "lof_cv_summary.csv", index=False)
    lof.paired_folds.to_csv(paths.results_dir / "lof_paired_folds.csv", index=False)
    lof.paired_summary.to_csv(paths.results_dir / "lof_paired_summary.csv", index=False)
    metric_columns = [column for metric in METRICS for column in [f"{metric}_mean", f"{metric}_sd"]]
    display(lof.summary[["condition", "model"] + metric_columns].round(6))
    display(lof.paired_summary.round(6))
    ap_table = lof.summary[["condition", "model", "AP_mean", "AP_sd"]].merge(
        lof.paired_summary[["condition", "model", "AP_difference_mean", "AP_difference_sd"]],
        on=["condition", "model"],
        validate="one_to_one",
    )
    display(ap_table.round(6))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for name in MODEL_SPECS:
        group = (
            lof.summary.loc[lof.summary.model == name]
            .set_index("condition")
            .loc[[c for c, _ in lof.conditions]]
        )
        ax.errorbar(range(3), group.AP_mean, yerr=group.AP_sd, marker="o", capsize=3, label=name)
    ax.set_xticks(range(3), [c for c, _ in lof.conditions])
    ax.set(xlabel="training-row condition", ylabel="AP mean ± SD", title="Five-fold validation AP")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    show_and_save("lof", 8, paths.figures_dir)
    return lof


def display_lof_removals(lof):
    """Input: lof. Return: None; display lof removals."""
    display(
        lof.removals[
            [
                "condition",
                "fold",
                "contamination",
                "training_count",
                "removed_count",
                "removed_fraction",
                "training_high_income_rate",
                "removed_high_income_rate",
                "retained_high_income_rate",
            ]
        ].round(6)
    )
    with pd.option_context("display.max_rows", None):
        display(lof.money.round(4))


def plot_lof_removals(lof, paths):
    """Input: lof, paths. Return: lof; plot lof removals."""
    first_one = lof.runs["LOF 1%"]["first_fold"]
    first_five = lof.runs["LOF 5%"]["first_fold"]
    assert np.array_equal(first_one["row_index"], first_five["row_index"])
    assert (first_one["Z"] != first_five["Z"]).nnz == 0
    lof.coordinates, pca = pca_projection(first_one["Z"])
    pd.DataFrame(
        {"component": [1, 2], "explained_variance_ratio": pca.explained_variance_ratio_}
    ).to_csv(paths.results_dir / "lof_pca_variance.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, condition in zip(axes, ["LOF 1%", "LOF 5%"]):
        mask = lof.runs[condition]["first_fold"]["removed"]
        ax.scatter(
            lof.coordinates[~mask, 0],
            lof.coordinates[~mask, 1],
            s=5,
            alpha=0.35,
            color="steelblue",
            label="retained",
        )
        ax.scatter(
            lof.coordinates[mask, 0],
            lof.coordinates[mask, 1],
            s=18,
            alpha=0.75,
            marker="x",
            color="crimson",
            label="removed",
        )
        ax.set(title=f"{condition}: fold 1 training; PCA only", xlabel="PC1", ylabel="PC2")
        ax.legend()
    fig.tight_layout()
    show_and_save("lof", 12, paths.figures_dir)
    return lof


def finish_lof(lof, paths):
    """Input: lof, paths. Return: None; finish lof."""
    assert len(lof.data.X_train) == 172459 and len(lof.data.X_dev) == 30000
    assert lof.data.X_dev.shape[1] == 33 and len(lof.data.folds) == 5
    assert len(lof.fold_results) == 60
    assert lof.fold_results.groupby(["condition", "model"]).size().eq(5).all()
    assert (
        len(lof.summary) == 12 and len(lof.paired_summary) == 12 and (len(lof.paired_folds) == 60)
    )
    assert len(lof.removals) == 15 and len(lof.money) == 80
    assert lof.fold_results.validation_count.eq(6000).all()
    assert lof.fold_results[["TN", "FP", "FN", "TP"]].sum(axis=1).eq(6000).all()
    assert lof.removals.loc[lof.removals.condition == "No removal", "removed_count"].eq(0).all()
    assert np.allclose(lof.removals.removed_fraction, lof.removals.removed_count / 24000)
    assert (
        lof.members.groupby(["condition", "fold"]).size().sum() == lof.removals.removed_count.sum()
    )
    assert lof.fold_results.loc[lof.fold_results.k == 33, "MI_seconds"].eq(0).all()
    assert all((item["num_threads"] == 1 for item in threadpool_info()))
    total_seconds = time.perf_counter() - lof.started
    pd.DataFrame(
        [
            {
                "total_seconds": total_seconds,
                "captured_fit_diagnostics": len(lof.diagnostics),
                "python": platform.python_version(),
                "sklearn": sklearn.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "native_threads": 1,
            }
        ]
    ).to_csv(paths.results_dir / "lof_execution.csv", index=False)
    print("Final checks passed.")
    print(f"Total execution time: {total_seconds:.2f} seconds")


def start_iforest(paths):
    """Input: paths. Return: iforest; start iforest."""
    iforest = SimpleNamespace()
    iforest.started = time.perf_counter()
    iforest.data = load_training_data(paths.root)
    print(
        f"CV rows: {len(iforest.data.X_dev):,}; original features: {iforest.data.X_dev.shape[1]}; folds: {len(iforest.data.folds)}"
    )
    display(
        pd.DataFrame(
            [
                {"model": name, "k": spec["k"], "params": json.dumps(spec["params"])}
                for name, spec in MODEL_SPECS.items()
            ]
        )
    )
    return iforest


def evaluate_iforest(lof, iforest, paths):
    """Input: lof, iforest, paths. Return: iforest; evaluate iforest."""
    iforest.conditions = [
        ("No removal", None),
        ("Isolation Forest 1%", 0.01),
        ("Isolation Forest 5%", 0.05),
    ]
    iforest.runs = {}
    for condition, contamination in iforest.conditions:
        print(f"Running {condition}", flush=True)
        iforest.runs[condition] = run_outlier_cv(
            iforest.data, make_iforest, contamination, condition
        )
        iforest.fold_results = pd.concat(
            [run["folds"] for run in iforest.runs.values()], ignore_index=True
        )
        iforest.removals = pd.concat(
            [run["removals"] for run in iforest.runs.values()], ignore_index=True
        )
        diagnostic_frames = [
            run["warnings"] for run in iforest.runs.values() if not run["warnings"].empty
        ]
        iforest.diagnostics = (
            pd.concat(diagnostic_frames, ignore_index=True)
            if diagnostic_frames
            else pd.DataFrame(columns=WARNING_COLUMNS)
        )
        iforest.fold_results.to_csv(paths.results_dir / "iforest_cv_folds.csv", index=False)
        iforest.removals.to_csv(paths.results_dir / "iforest_removals.csv", index=False)
        iforest.diagnostics.to_csv(paths.results_dir / "iforest_fit_diagnostics.csv", index=False)
    iforest.money = pd.concat(
        [run["money"] for run in iforest.runs.values() if not run["money"].empty], ignore_index=True
    )
    iforest.members = pd.concat(
        [run["members"] for run in iforest.runs.values() if not run["members"].empty],
        ignore_index=True,
    )
    iforest.money.to_csv(paths.results_dir / "iforest_money_statistics.csv", index=False)
    iforest.members.to_csv(paths.results_dir / "iforest_removed_rows.csv", index=False)
    lof_folds = lof.fold_results.copy()
    iforest_folds = iforest.fold_results.loc[iforest.fold_results.condition != "No removal"]
    iforest.combined_cv_folds = pd.concat([lof_folds, iforest_folds], ignore_index=True)
    iforest.combined_cv_folds.to_csv(paths.results_dir / "outlier_cv_folds.csv", index=False)
    print(f"Captured fit diagnostics: {len(iforest.diagnostics)}")
    if not iforest.diagnostics.empty:
        display(
            iforest.diagnostics.groupby(["condition", "phase", "category"])
            .size()
            .rename("count")
            .reset_index()
        )
    return iforest


def summarize_iforest(iforest, paths):
    """Input: iforest, paths. Return: iforest; summarize iforest."""
    iforest.summary = summarize_outlier_results(iforest.fold_results)
    iforest.paired_folds, iforest.paired_summary = paired_outlier_differences(iforest.fold_results)
    iforest.summary.to_csv(paths.results_dir / "iforest_cv_summary.csv", index=False)
    iforest.paired_folds.to_csv(paths.results_dir / "iforest_paired_folds.csv", index=False)
    iforest.paired_summary.to_csv(paths.results_dir / "iforest_paired_summary.csv", index=False)
    metric_columns = [column for metric in METRICS for column in [f"{metric}_mean", f"{metric}_sd"]]
    display(iforest.summary[["condition", "model"] + metric_columns].round(6))
    display(iforest.paired_summary.round(6))
    ap_table = iforest.summary[["condition", "model", "AP_mean", "AP_sd"]].merge(
        iforest.paired_summary[["condition", "model", "AP_difference_mean", "AP_difference_sd"]],
        on=["condition", "model"],
        validate="one_to_one",
    )
    display(ap_table.round(6))
    return iforest


def summarize_combined_outliers(iforest, paths):
    """Input: iforest, paths. Return: iforest; summarize combined outliers."""
    iforest.combined_summary = summarize_outlier_results(iforest.combined_cv_folds)
    iforest.combined_paired_folds, iforest.combined_paired_summary = paired_outlier_differences(
        iforest.combined_cv_folds
    )
    iforest.combined_summary.to_csv(paths.results_dir / "outlier_cv_summary.csv", index=False)
    iforest.combined_paired_folds.to_csv(
        paths.results_dir / "outlier_paired_folds.csv", index=False
    )
    iforest.combined_paired_summary.to_csv(
        paths.results_dir / "outlier_paired_summary.csv", index=False
    )
    combined_ap_table = iforest.combined_summary[["condition", "model", "AP_mean", "AP_sd"]].merge(
        iforest.combined_paired_summary[
            ["condition", "model", "AP_difference_mean", "AP_difference_sd"]
        ],
        on=["condition", "model"],
        validate="one_to_one",
    )
    display(combined_ap_table.round(6))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    plot_conditions = [
        "No removal",
        "LOF 1%",
        "LOF 5%",
        "Isolation Forest 1%",
        "Isolation Forest 5%",
    ]
    for name in MODEL_SPECS:
        group = (
            iforest.combined_summary.loc[iforest.combined_summary.model == name]
            .set_index("condition")
            .loc[plot_conditions]
        )
        ax.errorbar(
            range(len(plot_conditions)),
            group.AP_mean,
            yerr=group.AP_sd,
            marker="o",
            capsize=3,
            label=name,
        )
    ax.set_xticks(range(len(plot_conditions)), plot_conditions, rotation=15)
    ax.set(xlabel="training-row condition", ylabel="AP mean ± SD", title="Five-fold validation AP")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    show_and_save("iforest", 8, paths.figures_dir)
    return iforest


def display_iforest_removals(iforest):
    """Input: iforest. Return: None; display iforest removals."""
    display(
        iforest.removals[
            [
                "condition",
                "fold",
                "contamination",
                "training_count",
                "removed_count",
                "removed_fraction",
                "training_high_income_rate",
                "removed_high_income_rate",
                "retained_high_income_rate",
            ]
        ].round(6)
    )
    with pd.option_context("display.max_rows", None):
        display(iforest.money.round(4))


def plot_iforest_removals(iforest, paths):
    """Input: iforest, paths. Return: iforest; plot iforest removals."""
    first_one = iforest.runs["Isolation Forest 1%"]["first_fold"]
    first_five = iforest.runs["Isolation Forest 5%"]["first_fold"]
    assert np.array_equal(first_one["row_index"], first_five["row_index"])
    assert (first_one["Z"] != first_five["Z"]).nnz == 0
    iforest.coordinates, pca = pca_projection(first_one["Z"])
    pd.DataFrame(
        {"component": [1, 2], "explained_variance_ratio": pca.explained_variance_ratio_}
    ).to_csv(paths.results_dir / "iforest_pca_variance.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, condition in zip(axes, ["Isolation Forest 1%", "Isolation Forest 5%"]):
        mask = iforest.runs[condition]["first_fold"]["removed"]
        ax.scatter(
            iforest.coordinates[~mask, 0],
            iforest.coordinates[~mask, 1],
            s=5,
            alpha=0.35,
            color="steelblue",
            label="retained",
        )
        ax.scatter(
            iforest.coordinates[mask, 0],
            iforest.coordinates[mask, 1],
            s=18,
            alpha=0.75,
            marker="x",
            color="crimson",
            label="removed",
        )
        ax.set(title=f"{condition}: fold 1 training; PCA only", xlabel="PC1", ylabel="PC2")
        ax.legend()
    fig.tight_layout()
    show_and_save("iforest", 12, paths.figures_dir)
    return iforest


def finish_iforest(iforest, paths):
    """Input: iforest, paths. Return: None; finish iforest."""
    assert len(iforest.data.X_train) == 172459 and len(iforest.data.X_dev) == 30000
    assert iforest.data.X_dev.shape[1] == 33 and len(iforest.data.folds) == 5
    assert len(iforest.fold_results) == 60
    assert iforest.fold_results.groupby(["condition", "model"]).size().eq(5).all()
    assert (
        len(iforest.summary) == 12
        and len(iforest.paired_summary) == 12
        and (len(iforest.paired_folds) == 60)
    )
    assert len(iforest.removals) == 15 and len(iforest.money) == 80
    assert len(iforest.combined_cv_folds) == 100
    assert iforest.combined_cv_folds.groupby(["condition", "model"]).size().eq(5).all()
    assert set(iforest.combined_cv_folds.condition) == {
        "No removal",
        "LOF 1%",
        "LOF 5%",
        "Isolation Forest 1%",
        "Isolation Forest 5%",
    }
    assert len(iforest.combined_paired_folds) == 100
    assert iforest.fold_results.validation_count.eq(6000).all()
    assert iforest.fold_results[["TN", "FP", "FN", "TP"]].sum(axis=1).eq(6000).all()
    assert (
        iforest.removals.loc[iforest.removals.condition == "No removal", "removed_count"]
        .eq(0)
        .all()
    )
    assert np.allclose(iforest.removals.removed_fraction, iforest.removals.removed_count / 24000)
    for condition, contamination in [("Isolation Forest 1%", 0.01), ("Isolation Forest 5%", 0.05)]:
        observed = iforest.removals.loc[iforest.removals.condition == condition, "removed_fraction"]
        assert np.allclose(observed, contamination, atol=1 / 24000, rtol=0)
    assert (
        iforest.members.groupby(["condition", "fold"]).size().sum()
        == iforest.removals.removed_count.sum()
    )
    assert iforest.fold_results.loc[iforest.fold_results.k == 33, "MI_seconds"].eq(0).all()
    assert all((item["num_threads"] == 1 for item in threadpool_info()))
    total_seconds = time.perf_counter() - iforest.started
    pd.DataFrame(
        [
            {
                "total_seconds": total_seconds,
                "captured_fit_diagnostics": len(iforest.diagnostics),
                "python": platform.python_version(),
                "sklearn": sklearn.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "native_threads": 1,
            }
        ]
    ).to_csv(paths.results_dir / "iforest_execution.csv", index=False)
    print("Final checks passed.")
    print(f"Total execution time: {total_seconds:.2f} seconds")


def describe_clusters(km, ward, paths):
    """Input: km, ward, paths. Return: cluster_summary; describe clusters."""
    cluster_summary = SimpleNamespace()
    cluster_summary.full_mi = rank_features_by_mi(km.data.X_train, km.data.y_train)
    cluster_summary.data = load_training_data(paths.root)
    cluster_summary.X, cluster_summary.y = clustering_sample(
        cluster_summary.data.X_dev, cluster_summary.data.y_dev
    )
    kmeans_assignments = km.membership.copy()
    ward_assignments = ward.membership.copy()
    for frame in [kmeans_assignments, ward_assignments]:
        assert len(frame) == 10000
        assert np.array_equal(frame.row_index.to_numpy(), cluster_summary.X.index.to_numpy())
    cluster_summary.assignment_sources = {
        "K-Means": (kmeans_assignments, "cluster_k_"),
        "Ward": (ward_assignments, "ward_cluster_k_"),
    }
    categorical_features = [
        feature
        for feature in cluster_summary.full_mi.feature.head(17)
        if feature not in NUMERIC_COLUMNS
    ]
    numeric_rows, categorical_rows = ([], [])
    for method, (frame, prefix) in cluster_summary.assignment_sources.items():
        labels = frame[f"{prefix}4"].to_numpy()
        for cluster in sorted(np.unique(labels)):
            mask = labels == cluster
            group = cluster_summary.X.loc[mask]
            numeric_rows.append(
                {
                    "method": method,
                    "k": 4,
                    "cluster": int(cluster),
                    "count": int(mask.sum()),
                    "high_income_rate": float(cluster_summary.y.iloc[mask].mean()),
                    **{f"{column}_mean": float(group[column].mean()) for column in NUMERIC_COLUMNS},
                }
            )
            for feature in categorical_features:
                counts = group[feature].fillna("Missing").astype(str).value_counts(dropna=False)
                mode_count = int(counts.max())
                mode = sorted(counts.index[counts == mode_count].tolist())[0]
                categorical_rows.append(
                    {
                        "method": method,
                        "k": 4,
                        "cluster": int(cluster),
                        "feature": feature,
                        "mode": mode,
                        "mode_count": mode_count,
                        "mode_fraction": mode_count / len(group),
                    }
                )
    cluster_summary.numeric = pd.DataFrame(numeric_rows)
    cluster_summary.categorical = pd.DataFrame(categorical_rows)
    cluster_summary.numeric.to_csv(
        paths.results_dir / "summary_cluster_numeric_k4.csv", index=False
    )
    cluster_summary.categorical.to_csv(
        paths.results_dir / "summary_cluster_categorical_k4.csv", index=False
    )
    with pd.option_context("display.max_columns", None, "display.max_rows", None):
        display(cluster_summary.numeric.round(6))
        display(cluster_summary.categorical.round(6))
    cross = pd.crosstab(
        kmeans_assignments.cluster_k_4,
        ward_assignments.ward_cluster_k_4,
        rownames=["kmeans_cluster"],
        colnames=["ward_cluster"],
    )
    cross.rename(columns=lambda value: f"ward_cluster_{value}").to_csv(
        paths.results_dir / "summary_cluster_crosstab_k4.csv", index_label="kmeans_cluster"
    )
    display(cross)
    return cluster_summary


def measure_cluster_purity(cluster_summary, paths):
    """Input: cluster_summary, paths. Return: cluster_summary; measure cluster purity."""
    purity_rows = []
    cluster_summary.purity_baseline = float(cluster_summary.y.eq(0).mean())
    for method, (frame, prefix) in cluster_summary.assignment_sources.items():
        for k in range(2, 11):
            labels = frame[f"{prefix}{k}"].to_numpy()
            assert len(np.unique(labels)) == k
            class_counts = pd.crosstab(labels, cluster_summary.y.to_numpy()).reindex(
                columns=[0, 1], fill_value=0
            )
            majority_count = int(class_counts.max(axis=1).sum())
            purity_rows.append(
                {
                    "method": method,
                    "k": k,
                    "majority_correct_count": majority_count,
                    "sample_count": len(cluster_summary.y),
                    "purity": majority_count / len(cluster_summary.y),
                    "single_cluster_baseline": cluster_summary.purity_baseline,
                    "difference_from_baseline": majority_count / len(cluster_summary.y)
                    - cluster_summary.purity_baseline,
                }
            )
    cluster_summary.purity = pd.DataFrame(purity_rows)
    cluster_summary.purity.to_csv(paths.results_dir / "summary_cluster_purity.csv", index=False)
    display(cluster_summary.purity.round(6))
    return cluster_summary


def plot_report_clusters_outliers(km, ward, lof, iforest, paths):
    """Input: km, ward, lof, iforest, paths. Return: None; plot report clusters outliers."""
    assert ward.common_k == km.common_k == 4
    assert np.array_equal(km.X.index, ward.X.index)
    assert np.array_equal(km.encoded, ward.encoded)
    coordinates = km.coordinates
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, title, labels in [
        (axes[0, 0], "K-Means: k=4", km.assignments[4]),
        (axes[0, 1], "Ward: k=4", ward.assignments[4]),
    ]:
        points = ax.scatter(
            coordinates[:, 0],
            coordinates[:, 1],
            c=labels,
            cmap=plt.get_cmap("tab10", 4),
            s=5,
            alpha=0.6,
            vmin=-0.5,
            vmax=3.5,
        )
        fig.colorbar(points, ax=ax, ticks=range(4), label="cluster")
        ax.set(title=title, xlabel="PC1", ylabel="PC2")
    projection = lof.coordinates
    first = lof.runs["LOF 5%"]["first_fold"]
    if_first = iforest.runs["Isolation Forest 5%"]["first_fold"]
    assert np.array_equal(first["row_index"], if_first["row_index"])
    assert (first["Z"] != if_first["Z"]).nnz == 0
    for ax, title, first in [
        (axes[1, 0], "LOF: 5%, fold 1 training", first),
        (axes[1, 1], "Isolation Forest: 5%, fold 1 training", if_first),
    ]:
        mask = first["removed"]
        ax.scatter(
            projection[~mask, 0],
            projection[~mask, 1],
            s=4,
            alpha=0.3,
            label="retained",
            color="steelblue",
        )
        ax.scatter(
            projection[mask, 0],
            projection[mask, 1],
            s=12,
            alpha=0.7,
            marker="x",
            label="removed",
            color="crimson",
        )
        ax.set(title=title, xlabel="PC1", ylabel="PC2")
        ax.legend()
    fig.tight_layout()
    save_figure(fig, "fig3_clusters_outliers.png", paths.figures_dir)
    plt.show()


def plot_report_cluster_scores(km, ward, paths):
    """Input: km, ward, paths. Return: None; plot report cluster scores."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, metric in zip(axes, ["Silhouette", "Calinski_Harabasz", "Davies_Bouldin"]):
        for method, frame in [("K-Means", km.scores), ("Ward", ward.scores)]:
            ax.plot(frame.k, frame[metric], "o-", label=method)
        ax.set(
            title=metric.replace("_", " "),
            xlabel="clusters",
            ylabel=metric.replace("_", " "),
            xticks=range(2, 11),
        )
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    save_figure(fig, "fig4_cluster_scores.png", paths.figures_dir)
    plt.show()


def compare_removed_rows(lof, iforest, paths):
    """Input: lof, iforest, paths. Return: outlier_overlap; compare removed rows."""
    overlap_rows = []
    for contamination in [0.01, 0.05]:
        left_condition = f"LOF {int(contamination * 100)}%"
        right_condition = f"Isolation Forest {int(contamination * 100)}%"
        for fold in range(1, 6):
            left = set(
                lof.members.loc[
                    (lof.members.condition == left_condition) & (lof.members.fold == fold),
                    "row_index",
                ]
            )
            right = set(
                iforest.members.loc[
                    (iforest.members.condition == right_condition) & (iforest.members.fold == fold),
                    "row_index",
                ]
            )
            overlap_rows.append(
                {
                    "contamination": contamination,
                    "fold": fold,
                    "lof_removed": len(left),
                    "iforest_removed": len(right),
                    "intersection_count": len(left & right),
                    "union_count": len(left | right),
                }
            )
    outlier_overlap = pd.DataFrame(overlap_rows)
    outlier_overlap.to_csv(paths.results_dir / "outlier_removed_overlap.csv", index=False)
    display(outlier_overlap)
    return outlier_overlap


def build_report_numbers(km, ward, lof, iforest, cluster_summary, report, outlier_overlap):
    """Input: km, ward, lof, iforest, cluster_summary, report, outlier_overlap. Return: report; build report numbers."""
    for method, frame in [("K-Means", km.best_k), ("Ward", ward.best_k)]:
        for _, row in frame.iterrows():
            report.number(
                "clustering",
                "optimal k",
                method,
                row.metric,
                "k",
                int(row.k),
                "clustering scores k=2..10",
            )
            report.number(
                "clustering",
                "optimal score",
                method,
                row.metric,
                row.metric,
                row.value,
                "clustering scores k=2..10",
            )
    report.number(
        "clustering",
        "common k",
        "K-Means; Ward",
        "top-three Silhouette overlap",
        "k",
        ward.common_k,
        "smallest common top-three k",
    )
    numeric = cluster_summary.numeric
    report.frame(
        numeric,
        "cluster k=4",
        ["count", "high_income_rate"] + [f"{column}_mean" for column in NUMERIC_COLUMNS],
        ["k", "cluster"],
        model_column="method",
        source="cluster assignments and original training features",
    )
    purity_range = cluster_summary.purity.groupby("method").purity.agg(["min", "max"]).reset_index()
    report.frame(
        purity_range,
        "purity",
        ["min", "max"],
        model_column="method",
        source="cluster purity k=2..10",
    )
    report.number(
        "clustering",
        "single cluster purity",
        "",
        "10,000 rows",
        "purity",
        cluster_summary.purity_baseline,
        "majority income class",
    )
    for stage, removals, money, paired_summary in [
        ("lof", lof.removals, lof.money, lof.paired_summary),
        ("iforest", iforest.removals, iforest.money, iforest.paired_summary),
    ]:
        report.frame(
            removals,
            "outlier removals",
            [
                "removed_count",
                "removed_fraction",
                "training_high_income_rate",
                "removed_high_income_rate",
            ],
            ["condition", "fold"],
            source=stage + " training-only detector",
        )
        report.frame(
            money.loc[money.group == "removed"],
            "removed money",
            ["mean"],
            ["condition", "fold", "feature"],
            source=stage + " removed training rows",
        )
        report.frame(
            paired_summary,
            "outlier AP change",
            ["AP_difference_mean", "AP_difference_sd"],
            ["condition"],
            source="paired fold differences: " + stage,
        )
        report.frame(
            removals,
            "detector timing",
            ["detector_preprocessing_seconds", "detector_fit_seconds"],
            ["condition", "fold"],
            source=stage + " fit_predict",
        )
    report.frame(
        outlier_overlap,
        "shared removals",
        ["intersection_count"],
        ["contamination", "fold"],
        source="intersection of training-row IDs",
    )
    assert len(km.membership) == len(ward.membership) == 10000
    assert len(lof.fold_results) == len(iforest.fold_results) == 60
    assert len(cluster_summary.purity) == 18 and len(outlier_overlap) == 10
    return report
