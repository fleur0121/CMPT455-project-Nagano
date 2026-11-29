"""Classifier construction, fold-local feature selection, tuning, and test evaluation."""

import json
import time
import warnings

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

from .evaluation import classification_metrics
from .features import build_preprocessor, rank_features_by_mi

FEATURE_COUNTS = [5, 10, 15, 17, 20, 25, 33]
MODEL_SPECS = {
    "Random Forest": {
        "k": 33,
        "params": {
            "n_estimators": 400,
            "max_depth": 20,
            "min_samples_leaf": 1,
            "random_state": 42,
            "n_jobs": 1,
        },
    },
    "GaussianNB": {"k": 5, "params": {"var_smoothing": 1e-6}},
    "Logistic Regression": {"k": 17, "params": {"C": 0.1, "random_state": 42, "max_iter": 100}},
    "k-NN": {"k": 17, "params": {"n_neighbors": 51, "weights": "uniform", "n_jobs": 1}},
}
PARAMETER_GRIDS = {
    "Random Forest": {
        "n_estimators": [200, 400],
        "max_depth": [None, 20],
        "min_samples_leaf": [1, 5],
    },
    "GaussianNB": {"var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]},
    "Logistic Regression": {"C": [0.01, 0.1, 1, 10]},
    "k-NN": {"n_neighbors": [5, 15, 31, 51, 71, 101, 151], "weights": ["uniform", "distance"]},
}
CLASSIFIERS = {
    "Random Forest": RandomForestClassifier,
    "GaussianNB": GaussianNB,
    "Logistic Regression": LogisticRegression,
    "k-NN": KNeighborsClassifier,
}


def make_classifier(model_name):
    """Return a classifier with the fixed best parameters for training-only studies."""
    return CLASSIFIERS[model_name](**MODEL_SPECS[model_name]["params"])


def make_initial_classifier(model_name, params=None):
    """Return the initial classifier, with optional grid parameters applied."""
    settings = {} if params is None else dict(params)
    if model_name == "Random Forest":
        defaults = {"n_estimators": 200, "random_state": 42, "n_jobs": 1}
        defaults.update(settings)
        return RandomForestClassifier(**defaults)
    if model_name == "GaussianNB":
        defaults = {"var_smoothing": 1e-9}
        defaults.update(settings)
        return GaussianNB(**defaults)
    if model_name == "Logistic Regression":
        if settings.get("C", 1.0) == 10:
            settings.setdefault("max_iter", 200)
        return LogisticRegression(random_state=42, **settings)
    if model_name == "k-NN":
        return KNeighborsClassifier(n_jobs=1, **settings)
    raise ValueError(f"Unknown model: {model_name}")


def summarize_initial_folds(fold_results):
    """Return model-by-feature-count CV means and sample SD of AP."""
    return (
        fold_results.groupby(["model", "k"])
        .agg(
            AP_mean=("AP", "mean"),
            AP_sd=("AP", "std"),
            ROC_AUC_mean=("ROC_AUC", "mean"),
            Accuracy_mean=("Accuracy", "mean"),
            Precision_mean=("Precision", "mean"),
            Recall_mean=("Recall", "mean"),
            F1_mean=("F1", "mean"),
            MI_seconds_mean=("MI_seconds", "mean"),
            preprocessing_seconds_mean=("preprocessing_seconds", "mean"),
            fit_seconds_mean=("fit_seconds", "mean"),
            predict_seconds_mean=("predict_seconds", "mean"),
        )
        .reset_index()
    )


def fit_with_convergence_retries(
    model_name, factory, Z_fit, y_fit, record_attempt, on_failure, on_retry=None
):
    """Fit a factory-created estimator; return the model, time, and retry counts."""
    model = factory(None)
    started = time.perf_counter()
    attempts, convergence_count, warning_count = 0, 0, 0
    while True:
        attempt_started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(Z_fit, y_fit)
        attempt_seconds = time.perf_counter() - attempt_started
        limit = model.get_params().get("max_iter")
        convergence = any(issubclass(item.category, ConvergenceWarning) for item in caught)
        attempts += 1
        convergence_count += int(convergence)
        warning_count += len(caught)
        record_attempt(attempts, limit, attempt_seconds, convergence, caught)
        if not convergence:
            break
        if model_name != "Logistic Regression" or limit >= 25_600:
            on_failure()
            raise RuntimeError(f"Unresolved convergence warning: {model_name}")
        if on_retry is not None:
            on_retry(limit * 2)
        model = factory(limit * 2)
    return model, time.perf_counter() - started, attempts, convergence_count, warning_count


class ClassificationStudy:
    """Run one classifier pair with explicit data, diagnostics, and result tables."""

    def __init__(self, data, model_names, paths):
        """Store the fixed split and model names without fitting any estimator."""
        self.data, self.model_names, self.paths = data, list(model_names), paths
        names = set(self.model_names)
        if not names or not (
            names <= {"Random Forest", "GaussianNB"} or names <= {"Logistic Regression", "k-NN"}
        ):
            raise ValueError("Use one classifier family: RF/GaussianNB or LR/k-NN.")
        self.records_diagnostics = names <= {"Logistic Regression", "k-NN"}
        self.warning_rows, self.fit_attempt_rows = [], []
        self.final_predictions, self.final_models = {}, {}
        self.y_test = data.y_test
        self.started = time.perf_counter()

    def save_diagnostics(self):
        """Save LR/k-NN attempt and warning tables using their existing schemas."""
        if self.records_diagnostics:
            pd.DataFrame(
                self.warning_rows, columns=["context", "category", "message", "max_iter"]
            ).to_csv(self.paths.results_dir / "lr_knn_warnings.csv", index=False)
            pd.DataFrame(self.fit_attempt_rows).to_csv(
                self.paths.results_dir / "lr_knn_fit_attempts.csv", index=False
            )

    def fit_model(self, model_name, params, Z_fit, y_fit, context):
        """Return a fitted model and elapsed fit time, doubling LR limits if needed."""
        if not self.records_diagnostics:
            model = make_initial_classifier(model_name, params)
            started = time.perf_counter()
            model.fit(Z_fit, y_fit)
            return model, time.perf_counter() - started

        def factory(limit):
            """Return the selected classifier with an optional LR iteration limit."""
            settings = dict(params or {})
            if limit is not None:
                settings["max_iter"] = limit
            return make_initial_classifier(model_name, settings)

        def record_attempt(attempt, limit, attempt_seconds, convergence, caught):
            """Append one attempt and its captured warnings to the diagnostic lists."""
            self.fit_attempt_rows.append(
                {
                    "context": context,
                    "model": model_name,
                    "max_iter": limit,
                    "seconds": attempt_seconds,
                    "convergence_warning": convergence,
                }
            )
            for item in caught:
                self.warning_rows.append(
                    {
                        "context": context,
                        "category": item.category.__name__,
                        "message": str(item.message),
                        "max_iter": limit,
                    }
                )
                print(
                    f"{context}: {item.category.__name__}, max_iter={limit}: {item.message}",
                    flush=True,
                )

        def on_retry(limit):
            """Display the doubled LR limit before constructing the next estimator."""
            print(f"Retrying {context} with max_iter={limit}", flush=True)

        fitted = fit_with_convergence_retries(
            model_name, factory, Z_fit, y_fit, record_attempt, self.save_diagnostics, on_retry
        )
        return fitted[0], fitted[1]

    def run_cv(self, model_name, k, params=None, stage="initial"):
        """Return five validation rows with fold-local MI, preprocessing, and timings."""
        rows = []
        for fold_number, (train_idx, valid_idx) in enumerate(self.data.folds, start=1):
            X_fit, y_fit = self.data.X_dev.iloc[train_idx], self.data.y_dev.iloc[train_idx]
            X_valid, y_valid = self.data.X_dev.iloc[valid_idx], self.data.y_dev.iloc[valid_idx]
            mi_seconds = 0.0
            if k == self.data.X_dev.shape[1]:
                selected = list(X_fit.columns)
            else:
                started = time.perf_counter()
                ranking = rank_features_by_mi(X_fit, y_fit)
                selected = ranking["feature"].head(k).tolist()
                mi_seconds = time.perf_counter() - started
            X_fit_k, X_valid_k = X_fit[selected], X_valid[selected]
            preprocessor = build_preprocessor(X_fit_k, log_money=False)
            started = time.perf_counter()
            Z_fit = preprocessor.fit_transform(X_fit_k)
            Z_valid = preprocessor.transform(X_valid_k)
            if model_name == "GaussianNB" and hasattr(Z_fit, "toarray"):
                Z_fit, Z_valid = Z_fit.toarray(), Z_valid.toarray()
            preprocessing_seconds = time.perf_counter() - started
            context = f"{stage}/{model_name}/k={k}/fold={fold_number}/params={params}"
            model, fit_seconds = self.fit_model(model_name, params, Z_fit, y_fit, context)
            started = time.perf_counter()
            probability = model.predict_proba(Z_valid)[:, 1]
            predict_seconds = time.perf_counter() - started
            metrics = classification_metrics(y_valid, probability)
            timings = {
                "MI_seconds": mi_seconds,
                "preprocessing_seconds": preprocessing_seconds,
                "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds,
            }
            if self.records_diagnostics:
                row = {"model": model_name, "k": k, "fold": fold_number, **metrics, **timings}
            else:
                row = {
                    "model": model_name,
                    "k": k,
                    "fold": fold_number,
                    **{
                        key: metrics[key]
                        for key in ["AP", "ROC_AUC", "Accuracy", "Precision", "Recall", "F1"]
                    },
                    **timings,
                    **{key: metrics[key] for key in ["TN", "FP", "FN", "TP"]},
                }
            if self.records_diagnostics:
                row.update(
                    max_iter=model.get_params().get("max_iter"),
                    selected_features=json.dumps(selected),
                )
            rows.append(row)
        self.save_diagnostics()
        return pd.DataFrame(rows)

    def initial_cv(self):
        """Evaluate all seven feature counts and return the initial CV summary."""
        all_folds = []
        for model_name in self.model_names:
            for k in FEATURE_COUNTS:
                print(f"Running {model_name}, {k} features ...", flush=True)
                all_folds.append(self.run_cv(model_name, k))
                if self.records_diagnostics:
                    pd.concat(all_folds, ignore_index=True).to_csv(
                        self.paths.results_dir / "lr_knn_cv_folds.csv", index=False
                    )
        self.fold_results = pd.concat(all_folds, ignore_index=True)
        self.summary = summarize_initial_folds(self.fold_results)
        if self.records_diagnostics:
            self.summary.to_csv(self.paths.results_dir / "lr_knn_cv_summary.csv", index=False)
        return self.summary

    def tune(self):
        """Fix the AP-selected k and return exhaustive grid-search and best tables."""
        self.chosen_k = (
            self.summary.sort_values(["model", "AP_mean", "k"], ascending=[True, False, True])
            .groupby("model", as_index=False)
            .first()[["model", "k"]]
            .set_index("model")["k"]
            .astype(int)
            .to_dict()
        )
        print("Feature count chosen from initial CV AP:", self.chosen_k)
        rows, folds = [], []
        for model_name in self.model_names:
            for candidate, params in enumerate(ParameterGrid(PARAMETER_GRIDS[model_name])):
                print(f"Tuning {model_name}, k={self.chosen_k[model_name]}: {params}", flush=True)
                scores = self.run_cv(model_name, self.chosen_k[model_name], params, stage="tuning")
                row = {"model": model_name, "k": self.chosen_k[model_name]}
                if self.records_diagnostics:
                    row["candidate"] = candidate
                row.update(params=params, AP_mean=scores["AP"].mean(), AP_sd=scores["AP"].std())
                metrics = (
                    [
                        "ROC_AUC",
                        "Accuracy",
                        "Precision",
                        "Recall",
                        "F1",
                        "MI_seconds",
                        "preprocessing_seconds",
                        "fit_seconds",
                        "predict_seconds",
                    ]
                    if self.records_diagnostics
                    else ["ROC_AUC", "F1", "fit_seconds", "predict_seconds"]
                )
                row.update({f"{metric}_mean": scores[metric].mean() for metric in metrics})
                rows.append(row)
                if self.records_diagnostics:
                    folds.append(scores.assign(candidate=candidate, params=json.dumps(params)))
                    pd.DataFrame(rows).assign(params=lambda f: f.params.map(json.dumps)).to_csv(
                        self.paths.results_dir / "lr_knn_tuning.csv", index=False
                    )
                    pd.concat(folds, ignore_index=True).to_csv(
                        self.paths.results_dir / "lr_knn_tuning_folds.csv", index=False
                    )
        self.tuning_summary = pd.DataFrame(rows)
        self.best_tuning = (
            self.tuning_summary.sort_values(["model", "AP_mean"], ascending=[True, False])
            .groupby("model", as_index=False)
            .first()
        )
        initial = self.summary[self.summary.apply(lambda r: r.k == self.chosen_k[r.model], axis=1)]
        columns = [
            "model",
            "k",
            "setting",
            "AP_mean",
            "ROC_AUC_mean",
            "F1_mean",
            "fit_seconds_mean",
            "predict_seconds_mean",
        ]
        self.comparison = pd.concat(
            [initial.assign(setting="initial"), self.best_tuning.assign(setting="best")],
            ignore_index=True,
        )[columns]
        if self.records_diagnostics:
            self.comparison.to_csv(
                self.paths.results_dir / "lr_knn_initial_vs_best.csv", index=False
            )
        return self.tuning_summary, self.best_tuning

    def evaluate_test(self):
        """Refit selected settings on all training rows and predict the test set once."""
        final_rows = []
        for _, choice in self.best_tuning.iterrows():
            model_name, k, params = choice.model, int(choice.k), choice.params
            mi_seconds = 0.0
            if k == self.data.X_train.shape[1]:
                selected = list(self.data.X_train.columns)
            else:
                started = time.perf_counter()
                self.ranking = rank_features_by_mi(self.data.X_train, self.data.y_train)
                selected = self.ranking["feature"].head(k).tolist()
                mi_seconds = time.perf_counter() - started
                if self.records_diagnostics:
                    name = (
                        "lr_final_mi.csv"
                        if model_name == "Logistic Regression"
                        else "knn_final_mi.csv"
                    )
                    self.ranking.to_csv(self.paths.results_dir / name, index=False)
            X_train_k, X_test_k = self.data.X_train[selected], self.data.X_test[selected]
            preprocessor = build_preprocessor(X_train_k, log_money=False)
            started = time.perf_counter()
            Z_train = preprocessor.fit_transform(X_train_k)
            Z_test = preprocessor.transform(X_test_k)
            if model_name == "GaussianNB" and hasattr(Z_train, "toarray"):
                Z_train, Z_test = Z_train.toarray(), Z_test.toarray()
            preprocessing_seconds = time.perf_counter() - started
            print(f"Final refit: {model_name}, k={k}, rows={len(self.data.X_train)}", flush=True)
            model, fit_seconds = self.fit_model(
                model_name, params, Z_train, self.data.y_train, f"final/{model_name}"
            )
            if self.records_diagnostics:
                row = {
                    "model": model_name,
                    "k": k,
                    "params": json.dumps(params),
                    "train_rows": len(self.data.X_train),
                    "test_rows": len(self.data.X_test),
                    "MI_seconds": mi_seconds,
                    "preprocessing_seconds": preprocessing_seconds,
                    "fit_seconds": fit_seconds,
                    "max_iter": model.get_params().get("max_iter"),
                    "selected_features": json.dumps(selected),
                    "status": "predicting",
                }
                final_rows.append(row)
                pd.DataFrame(final_rows).to_csv(
                    self.paths.results_dir / "lr_knn_test_results.csv", index=False
                )
            started = time.perf_counter()
            try:
                probability = model.predict_proba(Z_test)[:, 1]
            except (KeyboardInterrupt, MemoryError) as error:
                if not self.records_diagnostics:
                    raise
                row.update(
                    status=type(error).__name__, predict_seconds=time.perf_counter() - started
                )
                pd.DataFrame(final_rows).to_csv(
                    self.paths.results_dir / "lr_knn_test_results.csv", index=False
                )
                print(f"Prediction incomplete: {row}", flush=True)
                continue
            predict_seconds = time.perf_counter() - started
            metrics = classification_metrics(self.data.y_test, probability)
            predicted = (probability >= 0.5).astype(int)
            self.final_predictions[model_name] = probability, predicted
            self.final_models[model_name] = model, preprocessor, selected
            if self.records_diagnostics:
                row.update(predict_seconds=predict_seconds, status="complete")
                row.update(metrics)
                pd.DataFrame(final_rows).to_csv(
                    self.paths.results_dir / "lr_knn_test_results.csv", index=False
                )
                self.save_diagnostics()
            else:
                final_rows.append(
                    {
                        "model": model_name,
                        "k": k,
                        "params": params,
                        "training_rows": len(self.data.X_train),
                        "test_rows": len(self.data.X_test),
                        "MI_seconds": mi_seconds,
                        "preprocessing_seconds": preprocessing_seconds,
                        "fit_seconds": fit_seconds,
                        "predict_seconds": predict_seconds,
                        **{
                            metric: metrics[metric]
                            for metric in ["AP", "ROC_AUC", "Accuracy", "Precision", "Recall", "F1"]
                        },
                    }
                )
        self.test_summary = pd.DataFrame(final_rows)
        return self.test_summary
