"""Clustering scores and training-only outlier evaluation."""

import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from .features import MONEY_COLUMNS, build_preprocessor, rank_features_by_mi
from .models import MODEL_SPECS, make_classifier
from .evaluation import METRICS, TIMINGS, WARNING_COLUMNS, classification_metrics, show_and_save


def prepare_clustering(X_sample):
    """Input: original sample features. Return: fitted preprocessor, dense space, fit seconds."""
    preprocessor = build_preprocessor(X_sample, log_money=False)
    started = time.perf_counter()
    Z = preprocessor.fit_transform(X_sample)
    if hasattr(Z, "toarray"):
        Z = Z.toarray()
    return preprocessor, Z, time.perf_counter() - started


def cluster_profiles(labels, y_sample, k):
    """Input: cluster labels, income labels, and k. Return: ordered cluster counts and income rates."""
    return (
        pd.DataFrame({"cluster": labels, "high_income": np.asarray(y_sample)})
        .groupby("cluster")
        .agg(count=("high_income", "size"), high_income_rate=("high_income", "mean"))
        .reset_index()
        .assign(k=k)[["k", "cluster", "count", "high_income_rate"]]
    )


def evaluate_clustering(Z, y_sample, clusterer_factory, cluster_counts=range(2, 11)):
    """Input: encoded rows, income labels, factory, and k values. Return: scores, profiles, assignments."""
    rows, profiles, assignments = [], [], {}
    for k in cluster_counts:
        estimator = clusterer_factory(k)
        started = time.perf_counter()
        labels = estimator.fit_predict(Z)
        fit_seconds = time.perf_counter() - started
        assert len(np.unique(labels)) == k
        scores, durations = {}, {}
        for name, score in [
            ("Silhouette", silhouette_score),
            ("Calinski_Harabasz", calinski_harabasz_score),
            ("Davies_Bouldin", davies_bouldin_score),
        ]:
            started = time.perf_counter()
            scores[name] = score(Z, labels)
            durations[name + "_seconds"] = time.perf_counter() - started
        rows.append(
            {
                "k": k,
                **scores,
                "fit_seconds": fit_seconds,
                "metrics_seconds": sum(durations.values()),
                **durations,
            }
        )
        assignments[k] = labels
        profiles.append(cluster_profiles(labels, y_sample, k))
        print(f"Completed clustering k={k}", flush=True)
    return pd.DataFrame(rows), pd.concat(profiles, ignore_index=True), assignments


def best_cluster_counts(scores):
    """Input: clustering scores. Return: best k per metric, breaking ties by smaller k."""
    rows = []
    for metric, ascending in [
        ("Silhouette", False),
        ("Calinski_Harabasz", False),
        ("Davies_Bouldin", True),
    ]:
        best = scores.sort_values([metric, "k"], ascending=[ascending, True]).iloc[0]
        rows.append(
            {
                "metric": metric,
                "direction": "min" if ascending else "max",
                "k": int(best["k"]),
                "value": best[metric],
            }
        )
    return pd.DataFrame(rows)


def pca_projection(Z):
    """Input: encoded rows. Return: two PCA coordinates and fitted PCA for display only."""
    if hasattr(Z, "toarray"):
        Z = Z.toarray()
    pca = PCA(n_components=2, random_state=42)
    return pca.fit_transform(Z), pca


def _record_warnings(caught, records, condition, fold, phase, model):
    """Input: captured warnings and run labels. Return: None; append diagnostic records."""
    for item in caught:
        if (
            item.category is DeprecationWarning
            and str(item.message).startswith(
                "scipy.optimize: The `disp` and `iprint` options of the L-BFGS-B solver are deprecated"
            )
        ):
            continue
        records.append(
            {
                "condition": condition,
                "fold": fold,
                "phase": phase,
                "model": model,
                "category": item.category.__name__,
                "message": str(item.message),
            }
        )


def run_outlier_cv(data, detector_factory, contamination, condition, model_names=None):
    """Input: training data, detector factory, contamination, and condition. Return: fold results and diagnostics.

    Fit detectors and feature ranking on training rows only; keep every validation row."""
    names = list(MODEL_SPECS) if model_names is None else list(model_names)
    rows, removals, money, members, warning_rows = [], [], [], [], []
    first_fold = None
    for fold_number, (fit_idx, valid_idx) in enumerate(data.folds, start=1):
        X_fit, y_fit = data.X_dev.iloc[fit_idx], data.y_dev.iloc[fit_idx]
        X_valid, y_valid = data.X_dev.iloc[valid_idx], data.y_dev.iloc[valid_idx]
        keep = np.ones(len(X_fit), dtype=bool)
        detector_preprocessing_seconds, detector_fit_seconds = 0.0, 0.0
        if contamination is not None:
            detector_preprocessor = build_preprocessor(X_fit, log_money=False)
            started = time.perf_counter()
            Z_detector = detector_preprocessor.fit_transform(X_fit)
            detector_preprocessing_seconds = time.perf_counter() - started
            detector = detector_factory(contamination)
            started = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                flags = np.asarray(detector.fit_predict(Z_detector))
            detector_fit_seconds = time.perf_counter() - started
            _record_warnings(caught, warning_rows, condition, fold_number, "detector", "")
            assert set(np.unique(flags)).issubset({-1, 1})
            keep = flags != -1
            if fold_number == 1:
                first_fold = {
                    "Z": Z_detector,
                    "removed": ~keep,
                    "row_index": X_fit.index.to_numpy(),
                }
        removed_count = int((~keep).sum())
        removal = {
            "condition": condition,
            "fold": fold_number,
            "contamination": contamination,
            "training_count": len(X_fit),
            "retained_count": int(keep.sum()),
            "removed_count": removed_count,
            "removed_fraction": removed_count / len(X_fit),
            "training_high_income_rate": float(y_fit.mean()),
            "removed_high_income_rate": (
                float(y_fit.iloc[~keep].mean()) if removed_count else np.nan
            ),
            "retained_high_income_rate": float(y_fit.iloc[keep].mean()),
            "detector_preprocessing_seconds": detector_preprocessing_seconds,
            "detector_fit_seconds": detector_fit_seconds,
        }
        removals.append(removal)
        if contamination is not None:
            members.extend(
                {"condition": condition, "fold": fold_number, "row_index": int(index)}
                for index in X_fit.index[~keep]
            )
            for group, mask in [("removed", ~keep), ("retained", keep)]:
                for column in MONEY_COLUMNS:
                    values = X_fit.loc[mask, column]
                    stats = values.describe(percentiles=[0.25, 0.5, 0.75]).to_dict()
                    money.append(
                        {
                            "condition": condition,
                            "fold": fold_number,
                            "group": group,
                            "feature": column,
                            **stats,
                        }
                    )
        X_retained, y_retained = X_fit.iloc[keep], y_fit.iloc[keep]
        assert y_retained.nunique() == 2
        for model_name in names:
            k = MODEL_SPECS[model_name]["k"]
            mi_seconds = 0.0
            if k == X_retained.shape[1]:
                selected = list(X_retained.columns)
            else:
                started = time.perf_counter()
                ranking = rank_features_by_mi(X_retained, y_retained)
                selected = ranking["feature"].head(k).tolist()
                mi_seconds = time.perf_counter() - started
            X_fit_k, X_valid_k = X_retained[selected], X_valid[selected]
            preprocessor = build_preprocessor(X_fit_k, log_money=False)
            started = time.perf_counter()
            Z_fit = preprocessor.fit_transform(X_fit_k)
            Z_valid = preprocessor.transform(X_valid_k)
            if model_name == "GaussianNB" and hasattr(Z_fit, "toarray"):
                Z_fit, Z_valid = Z_fit.toarray(), Z_valid.toarray()
            preprocessing_seconds = time.perf_counter() - started
            model = make_classifier(model_name)
            started = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(Z_fit, y_retained)
            fit_seconds = time.perf_counter() - started
            _record_warnings(caught, warning_rows, condition, fold_number, "classifier", model_name)
            started = time.perf_counter()
            probability = model.predict_proba(Z_valid)[:, 1]
            predict_seconds = time.perf_counter() - started
            rows.append(
                {
                    **removal,
                    "model": model_name,
                    "k": k,
                    "validation_count": len(X_valid),
                    **classification_metrics(y_valid, probability),
                    "MI_seconds": mi_seconds,
                    "preprocessing_seconds": preprocessing_seconds,
                    "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                    "selected_features": json.dumps(selected),
                }
            )
        print(f"Completed {condition}, fold {fold_number}/5", flush=True)
    return {
        "folds": pd.DataFrame(rows),
        "removals": pd.DataFrame(removals),
        "money": pd.DataFrame(money),
        "members": pd.DataFrame(members),
        "warnings": pd.DataFrame(warning_rows, columns=WARNING_COLUMNS),
        "first_fold": first_fold,
    }


def summarize_outlier_results(fold_results):
    """Input: fold results. Return: condition/model means and sample standard deviations."""
    columns = METRICS + TIMINGS
    result = fold_results.groupby(["condition", "model"])[columns].agg(["mean", "std"])
    result.columns = [
        f"{metric}_{'sd' if statistic == 'std' else statistic}"
        for metric, statistic in result.columns
    ]
    return result.reset_index()


def paired_outlier_differences(fold_results, baseline_condition="No removal"):
    """Input: fold results and baseline condition. Return: paired differences and their summary."""
    baseline = fold_results.loc[
        fold_results.condition == baseline_condition, ["model", "fold"] + METRICS
    ]
    paired = fold_results.merge(
        baseline, on=["model", "fold"], suffixes=("", "_baseline"), validate="many_to_one"
    )
    for metric in METRICS:
        paired[metric + "_difference"] = paired[metric] - paired[metric + "_baseline"]
    columns = [metric + "_difference" for metric in METRICS]
    summary = paired.groupby(["condition", "model"])[columns].agg(["mean", "std"])
    summary.columns = [
        f"{metric}_{'sd' if statistic == 'std' else statistic}"
        for metric, statistic in summary.columns
    ]
    return paired[["condition", "model", "fold"] + columns], summary.reset_index()


def make_kmeans(k):
    """Input: cluster count. Return: the seeded K-Means estimator."""
    return KMeans(n_clusters=k, n_init=10, random_state=42)


def make_lof(contamination):
    """Input: removal fraction. Return: training-only LOF with fixed neighbors."""
    return LocalOutlierFactor(n_neighbors=20, contamination=contamination, novelty=False, n_jobs=1)


def make_iforest(contamination):
    """Input: removal fraction. Return: the seeded Isolation Forest estimator."""
    return IsolationForest(n_estimators=100, contamination=contamination, random_state=42, n_jobs=1)


def plot_clusters(coordinates, assignments, k, title, figures_dir):
    """Input: PCA coordinates, labels, k, title, destination. Return: None; save and show plot."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    points = ax.scatter(
        coordinates[:, 0],
        coordinates[:, 1],
        c=assignments[k],
        cmap="tab10",
        s=7,
        alpha=0.6,
        vmin=-0.5,
        vmax=k - 0.5,
    )
    fig.colorbar(points, ax=ax, ticks=range(k), label="cluster")
    ax.set(title=title, xlabel="PC1", ylabel="PC2")
    fig.tight_layout()
    show_and_save("km", 10, figures_dir)
