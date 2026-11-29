"""Training-only preprocessing comparisons and PCA diagnostics."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from .features import build_preprocessor, select_features
from .evaluation import show_and_save


def encoded_feature_counts(X_train):
    """Input: full training predictors. Return: encoding counts fitted separately for 33 and 37 features."""
    feature_counts = []
    for include_migration in (False, True):
        X_variant = select_features(X_train, include_migration)
        preprocessor = build_preprocessor(X_variant, log_money=False)
        transformed = preprocessor.fit_transform(X_variant)
        feature_counts.append(
            {
                "migration": "keep" if include_migration else "drop",
                "original_features": X_variant.shape[1],
                "onehot_output_columns": transformed.shape[1],
                "sparse": bool(hasattr(transformed, "tocsr")),
            }
        )
    return feature_counts


def compare_preprocessing(X_dev, y_dev):
    """Input: stratified 30,000-row training sample and labels. Return: eight five-fold CV comparisons."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    for include_migration in (False, True):
        X_variant = select_features(X_dev, include_migration)
        for log_money in (False, True):
            for class_weight in (None, "balanced"):
                model = Pipeline(
                    [
                        ("preprocess", build_preprocessor(X_variant, log_money)),
                        (
                            "classifier",
                            LogisticRegression(
                                solver="liblinear",
                                max_iter=1000,
                                class_weight=class_weight,
                                random_state=42,
                            ),
                        ),
                    ]
                )
                scores = cross_validate(
                    model,
                    X_variant,
                    y_dev,
                    cv=folds,
                    scoring={"AP": "average_precision", "ROC_AUC": "roc_auc"},
                    n_jobs=1,
                    error_score="raise",
                )
                results.append(
                    {
                        "migration": "keep" if include_migration else "drop",
                        "money": "log1p" if log_money else "raw",
                        "class_weight": class_weight or "none",
                        "AP_mean": scores["test_AP"].mean(),
                        "AP_sd": np.std(scores["test_AP"], ddof=0),
                        "ROC_AUC_mean": scores["test_ROC_AUC"].mean(),
                        "fit_seconds_mean": scores["fit_time"].mean(),
                    }
                )
    comparison = pd.DataFrame(results).sort_values("AP_mean", ascending=False)
    return comparison


def display_pca_diagnostics(X_dev, y_dev, figures_dir):
    """Input: training sample, labels and figure directory. Return: None; display PCA summaries and save the projection."""
    X_pca_source = select_features(X_dev, include_migration=False)
    pca_preprocessor = build_preprocessor(X_pca_source, log_money=False)
    X_encoded = pca_preprocessor.fit_transform(X_pca_source).toarray()
    pca = PCA(random_state=42).fit(X_encoded)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    display(
        pd.DataFrame(
            {
                "explained_variance": [0.8, 0.9, 0.95, 0.99],
                "components_needed": [
                    int(np.searchsorted(cumulative, t) + 1) for t in (0.8, 0.9, 0.95, 0.99)
                ],
                "encoded_columns": X_encoded.shape[1],
            }
        )
    )
    feature_names = pca_preprocessor.get_feature_names_out()
    loadings = pd.DataFrame(
        {
            f"PC{i + 1}": pd.Series(pca.components_[i], index=feature_names)
            .abs()
            .sort_values(ascending=False)
            .head(5)
            .index
            for i in range(2)
        }
    )
    print("Largest absolute loadings:")
    display(loadings)
    components = pca.transform(X_encoded)[:, :2]
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    axes[0].plot(np.arange(1, len(cumulative) + 1), cumulative, color="#2878B5")
    for t in (0.8, 0.9, 0.95):
        axes[0].axhline(t, color="grey", linestyle=":", linewidth=1)
    axes[0].set_xlabel("number of principal components")
    axes[0].set_ylabel("cumulative explained variance")
    axes[0].set_title("PCA on one-hot encoded training sample")
    for label, name, color in ((0, "- 50000.", "#2878B5"), (1, "50000+.", "#D66027")):
        mask = y_dev.to_numpy() == label
        axes[1].scatter(
            components[mask, 0],
            components[mask, 1],
            s=4,
            alpha=0.35,
            color=color,
            label=f"{name} (n={mask.sum():,})",
        )
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    axes[1].set_title("First two principal components by income class")
    axes[1].legend(markerscale=4)
    year_values = X_pca_source["year"].to_numpy()
    for year, color in (("94", "#4C9F70"), ("95", "#8E5EA2")):
        mask = year_values == year
        axes[2].scatter(
            components[mask, 0],
            components[mask, 1],
            s=4,
            alpha=0.35,
            color=color,
            label=f"19{year} (n={mask.sum():,})",
        )
    axes[2].set_xlabel(axes[1].get_xlabel())
    axes[2].set_ylabel(axes[1].get_ylabel())
    axes[2].set_title("First two principal components by survey year")
    axes[2].legend(markerscale=4)
    fig.tight_layout()
    show_and_save("prep", 13, figures_dir)
