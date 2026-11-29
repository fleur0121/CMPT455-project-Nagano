"""Training-size experiments with fixed validation rows and paired feature counts."""

from itertools import product
import hashlib
import json
import platform
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from IPython.display import display
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_info
from .data import load_training_data
from .features import build_preprocessor, rank_features_by_mi
from .evaluation import classification_metrics, show_and_save
from .models import MODEL_SPECS, make_classifier, fit_with_convergence_retries

N_VALUES = [5000, 10000, 30000, 60000, 120000]
SEEDS = [0, 1, 2]
FEATURE_COUNTS = [17, 33]
MODELS = list(MODEL_SPECS)
TIME_COLUMNS = [
    "MI_seconds",
    "preprocessing_seconds",
    "fit_seconds",
    "predict_seconds",
    "total_seconds",
]
WARNING_COLUMNS = ["N", "random_state", "k", "model", "max_iter", "category", "message"]


class TrainingSizeStudy:
    """Evaluate paired 17/33-feature models for five sizes and three seeds."""

    def __init__(self, paths):
        """Store output paths and initialize empty result collections."""
        self.paths = paths
        self.started = time.perf_counter()
        self.records, self.sample_records, self.ranking_records = ([], [], [])
        self.fit_attempts, self.warning_records = ([], [])

    def fit_with_retries(self, model_name, Z_fit, y_fit, context):
        """Return a fitted best-setting model, fit time, and recorded retry counts."""

        def factory(limit):
            """Construct the fixed classifier with an optional LR iteration limit."""
            model = make_classifier(model_name)
            if limit is not None:
                model.set_params(max_iter=limit)
            return model

        def record_attempt(attempt, limit, seconds, convergence, caught):
            """Append attempt metadata and captured warnings using the result schema."""
            self.fit_attempts.append(
                {
                    **context,
                    "attempt": attempt,
                    "max_iter": limit,
                    "seconds": seconds,
                    "convergence_warning": convergence,
                }
            )
            for item in caught:
                self.warning_records.append(
                    {
                        **context,
                        "max_iter": limit,
                        "category": item.category.__name__,
                        "message": str(item.message),
                    }
                )

        return fit_with_convergence_retries(
            model_name, factory, Z_fit, y_fit, record_attempt, self.checkpoint
        )

    def prepare(self):
        """Create the fixed validation split and return no test data."""
        self.data = load_training_data(self.paths.root)
        self.X_pool, self.X_valid, self.y_pool, self.y_valid = train_test_split(
            self.data.X_train,
            self.data.y_train,
            test_size=20000,
            stratify=self.data.y_train,
            random_state=42,
        )
        self.training_ids = set(self.data.X_train.index)
        self.validation_ids = set(self.X_valid.index)
        assert (
            len(self.data.X_train) == 172459
            and len(self.X_pool) == 152459
            and (len(self.X_valid) == 20000)
        )
        assert set(self.X_pool.index).isdisjoint(self.validation_ids)
        assert set(self.X_pool.index) | self.validation_ids == self.training_ids
        assert self.validation_ids.issubset(self.training_ids)
        assert self.data.X_train.shape[1] == 33
        self.validation_index_sha256 = hashlib.sha256(
            self.X_valid.index.to_numpy(dtype=np.int64).tobytes()
        ).hexdigest()
        print(f"Training pool: {len(self.X_pool):,}; fixed validation rows: {len(self.X_valid):,}")
        display(
            pd.DataFrame(
                [
                    {
                        "model": name,
                        "params": json.dumps(spec["params"]),
                        "feature_counts": str(FEATURE_COUNTS),
                    }
                    for name, spec in MODEL_SPECS.items()
                ]
            )
        )

    def checkpoint(self):
        """Write the current run, sample, ranking, and fit diagnostic tables."""
        if self.records:
            pd.DataFrame(self.records).to_csv(
                self.paths.results_dir / "trainsize_runs.csv", index=False
            )
        if self.sample_records:
            pd.DataFrame(self.sample_records).to_csv(
                self.paths.results_dir / "trainsize_samples.csv", index=False
            )
        if self.ranking_records:
            pd.concat(self.ranking_records, ignore_index=True).to_csv(
                self.paths.results_dir / "trainsize_mi_rankings.csv", index=False
            )
        if self.fit_attempts:
            pd.DataFrame(self.fit_attempts).to_csv(
                self.paths.results_dir / "trainsize_fit_attempts.csv", index=False
            )
        pd.DataFrame(self.warning_records, columns=WARNING_COLUMNS).to_csv(
            self.paths.results_dir / "trainsize_warnings.csv", index=False
        )

    def run(self):
        """Run all 120 training-size conditions and checkpoint every result."""
        for N in N_VALUES:
            for seed in SEEDS:
                X_fit, _, y_fit, _ = train_test_split(
                    self.X_pool, self.y_pool, train_size=N, stratify=self.y_pool, random_state=seed
                )
                fit_ids = set(X_fit.index)
                assert len(X_fit) == N and X_fit.index.is_unique
                assert fit_ids.issubset(self.training_ids) and fit_ids.isdisjoint(
                    self.validation_ids
                )
                assert np.isclose(y_fit.mean(), self.y_pool.mean(), atol=1 / N, rtol=0)
                started = time.perf_counter()
                ranking = rank_features_by_mi(X_fit, y_fit)
                selected17 = ranking["feature"].head(17).tolist()
                sample_MI_seconds = time.perf_counter() - started
                self.sample_records.append(
                    {
                        "N": N,
                        "random_state": seed,
                        "sample_count": len(X_fit),
                        "sample_positive_count": int(y_fit.sum()),
                        "sample_positive_rate": y_fit.mean(),
                        "pool_positive_rate": self.y_pool.mean(),
                        "rate_tolerance": 1 / N,
                        "validation_count": len(self.X_valid),
                        "validation_overlap": len(fit_ids & self.validation_ids),
                        "training_membership_verified": fit_ids.issubset(self.training_ids),
                        "sample_index_sha256": hashlib.sha256(
                            X_fit.index.to_numpy(dtype=np.int64).tobytes()
                        ).hexdigest(),
                        "validation_index_sha256": self.validation_index_sha256,
                        "MI_seconds": sample_MI_seconds,
                        "selected_features_k17": json.dumps(selected17),
                    }
                )
                self.ranking_records.append(
                    ranking.assign(N=N, random_state=seed, rank=range(1, 34))
                )
                self.checkpoint()
                for k in FEATURE_COUNTS:
                    selected = selected17 if k == 17 else list(X_fit.columns)
                    mi_seconds = sample_MI_seconds if k == 17 else 0.0
                    for model_name in MODELS:
                        X_fit_k, X_valid_k = (X_fit[selected], self.X_valid[selected])
                        preprocessor = build_preprocessor(X_fit_k, log_money=False)
                        started = time.perf_counter()
                        Z_fit = preprocessor.fit_transform(X_fit_k)
                        Z_valid = preprocessor.transform(X_valid_k)
                        if model_name == "GaussianNB" and hasattr(Z_fit, "toarray"):
                            Z_fit, Z_valid = (Z_fit.toarray(), Z_valid.toarray())
                        preprocessing_seconds = time.perf_counter() - started
                        context = {"N": N, "random_state": seed, "k": k, "model": model_name}
                        model, fit_seconds, attempts, convergence_count, warning_count = (
                            self.fit_with_retries(model_name, Z_fit, y_fit, context)
                        )
                        started = time.perf_counter()
                        probability = model.predict_proba(Z_valid)[:, 1]
                        predict_seconds = time.perf_counter() - started
                        total_seconds = (
                            mi_seconds + preprocessing_seconds + fit_seconds + predict_seconds
                        )
                        self.records.append(
                            {
                                **context,
                                "training_count": len(X_fit),
                                "validation_count": len(self.X_valid),
                                "sample_positive_rate": y_fit.mean(),
                                "validation_positive_rate": self.y_valid.mean(),
                                "MI_seconds": mi_seconds,
                                "preprocessing_seconds": preprocessing_seconds,
                                "fit_seconds": fit_seconds,
                                "predict_seconds": predict_seconds,
                                "total_seconds": total_seconds,
                                **classification_metrics(self.y_valid, probability),
                                "encoded_features": Z_fit.shape[1],
                                "selected_features": json.dumps(selected),
                                "max_iter": model.get_params().get("max_iter"),
                                "fit_attempts": attempts,
                                "convergence_warning_count": convergence_count,
                                "fit_warning_count": warning_count,
                                "validation_index_sha256": self.validation_index_sha256,
                            }
                        )
                        self.checkpoint()
                        print(
                            f"[{len(self.records)}/120] N={N}, seed={seed}, k={k}, {model_name}: AP={self.records[-1]['AP']:.6f}, total={total_seconds:.3f}s, max_iter={self.records[-1]['max_iter']}, attempts={attempts}",
                            flush=True,
                        )
        self.runs = pd.DataFrame(self.records)
        self.samples = pd.DataFrame(self.sample_records)
        self.checkpoint()
        print(f"Captured fit diagnostics: {len(self.warning_records)}")

    def summarize(self):
        """Write and display means, ranges, paired ratios, and MI costs."""
        summary_columns = TIME_COLUMNS + ["AP", "ROC_AUC", "F1"]
        self.summary = self.runs.groupby(["N", "k", "model"])[summary_columns].agg(
            ["mean", "min", "max"]
        )
        self.summary.columns = [f"{metric}_{stat}" for metric, stat in self.summary.columns]
        self.summary = self.summary.reset_index()
        self.summary.to_csv(self.paths.results_dir / "trainsize_summary.csv", index=False)
        pair_columns = [
            "N",
            "random_state",
            "model",
            "total_seconds",
            "MI_seconds",
            "fit_seconds",
            "predict_seconds",
        ]
        self.paired = self.runs.loc[self.runs.k == 17, pair_columns].merge(
            self.runs.loc[self.runs.k == 33, pair_columns],
            on=["N", "random_state", "model"],
            suffixes=("_17", "_33"),
            validate="one_to_one",
        )
        self.paired["total_ratio"] = self.paired.total_seconds_17 / self.paired.total_seconds_33
        self.paired["MI_over_fit_predict_ratio"] = self.paired.MI_seconds_17 / (
            self.paired.fit_seconds_17 + self.paired.predict_seconds_17
        )
        self.paired.to_csv(self.paths.results_dir / "trainsize_paired_ratios.csv", index=False)
        self.ratio = self.paired.groupby(["N", "model"])[
            ["total_ratio", "MI_over_fit_predict_ratio"]
        ].agg(["mean", "min", "max"])
        self.ratio.columns = [f"{metric}_{stat}" for metric, stat in self.ratio.columns]
        self.ratio = self.ratio.reset_index()
        status_rows = []
        for (N, model_name), group in self.paired.groupby(["N", "model"]):
            values = group.total_ratio.to_numpy()
            status = (
                "all below 1"
                if (values < 1).all()
                else "all above 1" if (values > 1).all() else "mixed or equal"
            )
            status_rows.append(
                {
                    "N": N,
                    "model": model_name,
                    "repetitions": len(group),
                    "ratio_status": status,
                    "ratios_below_1": int((values < 1).sum()),
                    "ratios_above_1": int((values > 1).sum()),
                    "ratios_equal_1": int((values == 1).sum()),
                }
            )
        self.ratio = self.ratio.merge(
            pd.DataFrame(status_rows), on=["N", "model"], validate="one_to_one"
        )
        self.ratio.to_csv(self.paths.results_dir / "trainsize_ratio.csv", index=False)
        self.mi_summary = (
            self.samples.groupby("N")
            .agg(
                MI_seconds_mean=("MI_seconds", "mean"),
                MI_seconds_min=("MI_seconds", "min"),
                MI_seconds_max=("MI_seconds", "max"),
                repetitions=("MI_seconds", "size"),
            )
            .reset_index()
        )
        self.mi_summary.to_csv(self.paths.results_dir / "trainsize_mi_summary.csv", index=False)
        display(self.summary.round(6))
        display(self.ratio.round(6))
        display(self.mi_summary.round(6))

    def plot(self):
        """Display the four model panels and save the existing figure export."""
        for model_name in MODELS:
            fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
            for k in FEATURE_COUNTS:
                group = self.summary.loc[
                    (self.summary.model == model_name) & (self.summary.k == k)
                ].sort_values("N")
                for ax, metric in [(axes[0], "total_seconds"), (axes[2], "AP")]:
                    ax.plot(group.N, group[f"{metric}_mean"], marker="o", label=f"k={k}")
                    ax.fill_between(
                        group.N, group[f"{metric}_min"], group[f"{metric}_max"], alpha=0.15
                    )
            group = self.ratio.loc[self.ratio.model == model_name].sort_values("N")
            axes[1].plot(group.N, group.total_ratio_mean, marker="o", label="k=17 / k=33")
            axes[1].fill_between(group.N, group.total_ratio_min, group.total_ratio_max, alpha=0.15)
            axes[1].axhline(1, color="grey", linestyle="--", linewidth=1)
            axes[0].set(title="Total time including MI", ylabel="seconds")
            axes[1].set(title="Paired total-time ratio", ylabel="ratio")
            axes[2].set(title="Fixed validation AP", ylabel="AP")
            for ax in axes:
                ax.set_xscale("log")
                ax.set_xticks(N_VALUES, [f"{n:,}" for n in N_VALUES])
                ax.set_xlabel("training rows N")
                ax.tick_params(axis="x", rotation=25)
                ax.grid(True, alpha=0.3)
                ax.legend()
            fig.suptitle(model_name)
            fig.tight_layout()
            show_and_save("size", 10, self.paths.figures_dir)

    def validate(self):
        """Assert sample, split, result, and thread invariants and record execution time."""
        expected = set(product(N_VALUES, SEEDS, FEATURE_COUNTS, MODELS))
        actual = set(
            self.runs[["N", "random_state", "k", "model"]].itertuples(index=False, name=None)
        )
        assert len(self.runs) == 120 and actual == expected
        assert not self.runs.duplicated(["N", "random_state", "k", "model"]).any()
        assert self.runs.validation_count.eq(20000).all()
        assert self.runs.validation_index_sha256.nunique() == 1
        assert self.runs.training_count.eq(self.runs.N).all()
        assert self.runs.loc[self.runs.k == 33, "MI_seconds"].eq(0).all()
        assert (
            self.runs.loc[self.runs.k == 17]
            .groupby(["N", "random_state"])
            .MI_seconds.nunique()
            .eq(1)
            .all()
        )
        assert np.allclose(self.runs.total_seconds, self.runs[TIME_COLUMNS[:-1]].sum(axis=1))
        assert self.runs[["TN", "FP", "FN", "TP"]].sum(axis=1).eq(20000).all()
        assert len(self.samples) == 15 and len(pd.concat(self.ranking_records)) == 495
        assert (
            self.samples.validation_overlap.eq(0).all()
            and self.samples.training_membership_verified.all()
        )
        assert np.all(
            np.abs(self.samples.sample_positive_rate - self.samples.pool_positive_rate)
            <= self.samples.rate_tolerance
        )
        assert len(self.summary) == 40 and len(self.paired) == 60 and (len(self.ratio) == 20)
        assert self.ratio.repetitions.eq(3).all() and self.mi_summary.repetitions.eq(3).all()
        assert all((item["num_threads"] == 1 for item in threadpool_info()))
        assert make_classifier("Random Forest").get_params()["n_jobs"] == 1
        assert make_classifier("k-NN").get_params()["n_jobs"] == 1
        self.checkpoint()
        execution_seconds = time.perf_counter() - self.started
        lr_adjusted = self.runs.loc[
            (self.runs.model == "Logistic Regression") & (self.runs.max_iter > 100)
        ]
        pd.DataFrame(
            [
                {
                    "total_seconds": execution_seconds,
                    "completed_runs": len(self.runs),
                    "captured_fit_diagnostics": len(self.warning_records),
                    "LR_adjusted_conditions": len(lr_adjusted),
                    "python": platform.python_version(),
                    "sklearn": sklearn.__version__,
                    "pandas": pd.__version__,
                    "numpy": np.__version__,
                    "native_threads": 1,
                }
            ]
        ).to_csv(self.paths.results_dir / "trainsize_execution.csv", index=False)
        display(
            lr_adjusted[
                ["N", "random_state", "k", "max_iter", "fit_attempts", "convergence_warning_count"]
            ]
        )
        print("Final checks passed.")
        print(f"Captured fit diagnostics: {len(self.warning_records)}")
        print(f"Total execution time: {execution_seconds:.2f} seconds")
