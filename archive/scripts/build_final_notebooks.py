"""Build three standalone submission notebooks from the existing source cells."""

from __future__ import annotations

import ast
import argparse
import base64
import gzip
from io import StringIO
import json
from pathlib import Path
import re

import pandas as pd
from sklearn.model_selection import ParameterGrid


REPO = Path(__file__).resolve().parents[1]
DEST = REPO / "final_submission"
NAMES = {
    1: "1_eda_preprocessing.ipynb",
    2: "2_classification_feature_selection.ipynb",
    3: "3_clustering_outliers.ipynb",
}
SOURCE_NAMES = {
    "eda": "01_eda.ipynb", "prep": "02_preprocessing.ipynb",
    "rf": "03_classification_comparison.ipynb", "lr": "04_classification_lr_knn.ipynb",
    "km": "05_kmeans.ipynb", "lof": "06_lof_outliers.ipynb",
    "ward": "07_ward_clustering.ipynb", "iforest": "08_isolation_forest_outliers.ipynb",
    "summary": "09_summary_analysis.ipynb", "size": "10_training_size_feature_selection.ipynb",
}
SOURCES = {key: json.loads((REPO / "archive" / "notebooks" / value).read_text()) for key, value in SOURCE_NAMES.items()}
PREPROCESSING_ENVIRONMENT_AP = [0.6138426915714859, 0.6009390811566978, 0.5958167611627746,
                                0.5998595090884562, 0.6117266974678451]


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip().splitlines(keepends=True)}


def code(source):
    compile(source, "<generated cell>", "exec")
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": source.strip().splitlines(keepends=True)}


def text(key, index):
    return "".join(SOURCES[key]["cells"][index]["source"])


def tables(key, index):
    found = []
    for output in SOURCES[key]["cells"][index].get("outputs", []):
        if "text/html" in output.get("data", {}):
            found.extend(pd.read_html(StringIO("".join(output["data"]["text/html"])),
                                      flavor="lxml", index_col=0, keep_default_na=False))
    return found


def records(frame):
    return frame.astype(object).where(pd.notna(frame), None).to_dict("records")


def references():
    result = {}
    for path in sorted((REPO / "archive" / "results").glob("*.csv")):
        result[path.name] = {"rows": records(pd.read_csv(path)), "decimals": None}
    result["preprocessing_reference"] = {"rows": records(tables("prep", 7)[0]), "decimals": 4}
    result["rf_initial_reference"] = {"rows": records(tables("rf", 6)[0]), "decimals": 4}
    tree = ast.parse(text("rf", 10))
    grids = ast.literal_eval(next(node.value for node in tree.body if isinstance(node, ast.Assign)
                                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "parameter_grids"))
    parameters = [(name, params) for name, grid in grids.items() for params in ParameterGrid(grid)]
    tuning = tables("rf", 10)[0]
    for index in tuning.index:
        tuning.loc[index, "params"] = json.dumps(parameters[int(index)][1], sort_keys=True)
    result["rf_tuning_reference"] = {"rows": records(tuning), "decimals": 4}
    test = tables("rf", 12)[0]
    for index, row in test.iterrows():
        best = tuning.loc[tuning.model == row.model].sort_values("AP_mean", ascending=False).iloc[0]
        test.loc[index, "params"] = best.params
    result["rf_test_reference"] = {"rows": records(test), "decimals": 4}
    # Counts transcribed from the saved notebook 03 confusion-matrix figure.
    result["rf_confusion_reference"] = {"rows": [
        {"model": "Random Forest", "TN": 39184, "FP": 218, "FN": 2559, "TP": 1154},
        {"model": "GaussianNB", "TN": 28505, "FP": 10897, "FN": 597, "TP": 3116},
    ], "decimals": None}
    return result


BOOTSTRAP = r'''
from pathlib import Path
import ast
import base64
import gzip
import hashlib
import io
import json
import os
import platform
import time
import warnings

notebook_started = time.perf_counter()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import certifi
from IPython.display import display
from threadpoolctl import threadpool_info, threadpool_limits
get_ipython().run_line_magic("matplotlib", "inline")
thread_limit = threadpool_limits(limits=1)
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
ROOT = Path.cwd().resolve()
RESULTS_DIR = ROOT / "outputs" / "results"
FIGURES_DIR = ROOT / "outputs" / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
DATA_CSV = ROOT / "data" / "processed" / "census_income_adults.csv"
plt.rcParams["savefig.dpi"] = 220
SCOPES = {}
VERIFICATIONS = []
print(f"Python {platform.python_version()}; sklearn {sklearn.__version__}; pandas {pd.__version__}; numpy {np.__version__}")
'''


UTILITIES = r'''
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

def ensure_data():
    if not DATA_CSV.exists():
        frame = load_data()
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        frame.to_csv(DATA_CSV, index=False)
    return DATA_CSV

def load_local_df():
    return pd.read_csv(ensure_data(), skipinitialspace=True)

def normalize(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    if isinstance(value, str) and value[:1] in ("[", "{"):
        try:
            return json.dumps(json.loads(value), sort_keys=True)
        except (ValueError, TypeError):
            try:
                return json.dumps(ast.literal_eval(value), sort_keys=True)
            except (ValueError, SyntaxError, TypeError):
                pass
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return value

def verify_table(actual, name, partial=False):
    if name not in REFERENCES:
        return
    if any(token in name for token in ("execution", "ratio", "mi_summary", "source_precision", "initial_cv_times", "no_removal_timing")):
        return
    if name.endswith(("warnings.csv", "fit_diagnostics.csv", "fit_attempts.csv", "baseline_checks.csv")):
        return
    reference = pd.DataFrame(REFERENCES[name]["rows"])
    if reference.empty and actual.empty:
        return
    excluded = {"source", "source_decimal_places", "preprocessing_seconds"}
    columns = [column for column in reference.columns
               if "seconds" not in column and column not in excluded]
    missing = set(columns) - set(actual.columns)
    assert not missing, f"{name}: missing columns {missing}"
    a = pd.read_csv(io.StringIO(actual.to_csv(index=False)))
    b = reference.copy()
    decimals = REFERENCES[name]["decimals"]
    if decimals is not None:
        a = a.round(decimals)
        b = b.round(decimals)
    candidates = ["model", "method", "condition", "N", "random_state", "k", "fold", "fold_a", "fold_b", "params", "candidate", "attempt",
                  "row_index", "feature", "group", "cluster", "component", "rank",
                  "migration", "money", "class_weight", "metric", "setting", "kmeans_cluster"]
    keys = [key for key in candidates if key in columns]
    def keyed(frame):
        output = {}
        for index, row in frame.iterrows():
            values = {column: normalize(row[column]) for column in columns}
            key = tuple(values[key] for key in keys) if keys else (int(index),)
            assert key not in output, f"{name}: duplicate reference key {key}"
            output[key] = values
        return output
    expected, obtained = keyed(b), keyed(a)
    if partial:
        assert set(obtained).issubset(expected), f"{name}: unexpected partial keys"
    else:
        assert set(obtained) == set(expected), f"{name}: row keys differ"
    for key, values in obtained.items():
        for column, value in values.items():
            wanted = expected[key][column]
            if value != wanted:
                if (decimals is not None and isinstance(value, (int, float))
                        and isinstance(wanted, (int, float))
                        and abs(round(value * 10 ** decimals) - round(wanted * 10 ** decimals)) <= 1):
                    continue
                raise AssertionError(f"NON-TIME MISMATCH {name}, key={key}, column={column}, reference={wanted!r}, actual={value!r}")
    if not partial:
        VERIFICATIONS.append({"reference": name, "rows": len(actual), "columns": len(columns),
                              "decimal_places": decimals, "status": "matched"})

def verify_saved_outputs():
    for path in sorted(RESULTS_DIR.glob("*.csv")):
        if path.name in REFERENCES:
            verify_table(pd.read_csv(path), path.name)

def new_scope(name):
    scope = dict(globals())
    scope.update(repo_root=ROOT, results_dir=RESULTS_DIR, data_path=DATA_CSV,
                 experiment_started=time.perf_counter())
    SCOPES[name] = scope
    return scope

def run_stage_cell(name, source):
    scope = SCOPES[name] if name in SCOPES else new_scope(name)
    exec(compile(source, f"<{name}>", "exec"), scope)

def save_figure(figure, filename):
    figure.savefig(FIGURES_DIR / filename, dpi=220, bbox_inches="tight")

def show_and_save(name, cell_index, scope):
    for number in plt.get_fignums():
        save_figure(plt.figure(number), f"{name}_{cell_index}_{number}.png")
    plt.show()

REPORT_ROWS = []
def number(section, item, model, condition, metric, value, source):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, sort_keys=True)
    REPORT_ROWS.append({"section": section, "item": item, "model": model,
                        "condition": str(condition), "metric": metric,
                        "value": str(value), "source": source})

def report_frame(frame, section, value_columns, condition_columns=(), model_column="model", source=""):
    for _, row in frame.iterrows():
        condition = "; ".join(f"{key}={row[key]}" for key in condition_columns)
        model = row[model_column] if model_column in frame.columns else ""
        for metric in value_columns:
            number(section, metric, model, condition, metric, row[metric], source)

def finish(notebook_number):
    assert REPORT_ROWS
    report = pd.DataFrame(REPORT_ROWS)
    report.to_csv(RESULTS_DIR / f"report_numbers_{notebook_number}.csv", index=False)
    pd.DataFrame(VERIFICATIONS).to_csv(RESULTS_DIR / f"verification_{notebook_number}.csv", index=False)
    with pd.option_context("display.max_rows", None, "display.max_colwidth", None):
        display(report)
    assert all(item["num_threads"] == 1 for item in threadpool_info())
    elapsed = time.perf_counter() - notebook_started
    pd.DataFrame([{"notebook": notebook_number, "total_seconds": elapsed,
                   "python": platform.python_version(), "sklearn": sklearn.__version__,
                   "pandas": pd.__version__, "numpy": np.__version__, "native_threads": 1,
                   "report_rows": len(report)}]).to_csv(RESULTS_DIR / f"execution_{notebook_number}.csv", index=False)
    print("Final checks passed.")
    print(f"Report-number rows: {len(report)}")
    print(f"Total execution time: {elapsed:.2f} seconds")
'''


class HelperAdapter(ast.NodeTransformer):
    def visit_ImportFrom(self, node):
        if node.module in {"preprocessing", "data_loader", "unsupervised_common"}:
            return None
        return node

    def visit_If(self, node):
        if "__name__" in ast.unparse(node.test):
            return None
        if ast.unparse(node.test) == "not path.exists()":
            return ast.If(test=node.test, body=ast.parse("ensure_data()").body, orelse=[])
        return self.generic_visit(node)


def shared_code(refs):
    parts = []
    for name in ["data_loader.py", "preprocessing.py", "unsupervised_common.py"]:
        tree = HelperAdapter().visit(ast.parse((REPO / "src" / name).read_text()))
        parts.append(ast.unparse(ast.fix_missing_locations(tree)))
    encoded = base64.b64encode(gzip.compress(json.dumps(refs, allow_nan=False).encode(), mtime=0)).decode()
    parts.append(f"REFERENCES = json.loads(gzip.decompress(base64.b64decode({encoded!r})))")
    parts.append(UTILITIES)
    # Reference checking uses embedded results, not another notebook's CSV.
    source = "\n\n".join(parts)
    source = source.replace("saved = pd.read_csv(Path(repo_root) / 'archive/results/lr_knn_tuning_folds.csv')",
                            "saved = pd.DataFrame(REFERENCES['baseline_lr_knn_tuning']['rows'])" if "baseline_lr_knn_tuning" in refs
                            else "saved = pd.DataFrame(REFERENCES['lr_knn_tuning_folds.csv']['rows'])")
    return source


def notebook_references(number, refs):
    if number == 1:
        return {"preprocessing_reference": refs["preprocessing_reference"]}
    if number == 2:
        prefixes = ("rf_", "lr_", "knn_", "trainsize_", "summary_mi_", "summary_feature_")
    else:
        prefixes = ("kmeans_", "ward_", "clustering_", "lof_", "iforest_", "outlier_", "summary_cluster_")
    selected = {key: value for key, value in refs.items() if key.startswith(prefixes)}
    if number == 3:
        selected["baseline_lr_knn_tuning"] = refs["lr_knn_tuning_folds.csv"]
    return selected


class CellAdapter(ast.NodeTransformer):
    def visit_ImportFrom(self, node):
        if node.module in {"preprocessing", "data_loader", "unsupervised_common"}:
            return None
        return node

    def visit_Assign(self, node):
        names = {target.id for target in node.targets if isinstance(target, ast.Name)}
        if names & {"cwd", "repo_root", "results_dir", "data_path", "protected_paths", "input_hashes"}:
            return None
        if names == {"df"} and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "pd.read_csv":
            node.value = ast.parse("load_local_df()", mode="eval").body
        return self.generic_visit(node)

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Call) and ast.unparse(node.value.func) in {"sys.path.insert", "protected_paths.append"}:
            return None
        return self.generic_visit(node)

    def visit_If(self, node):
        if ast.unparse(node.test) == "not data_path.exists()":
            return None
        return self.generic_visit(node)

    def visit_Assert(self, node):
        expression = ast.unparse(node)
        if ("src" in expression and ".exists()" in expression) or "input_hashes" in expression:
            return None
        return self.generic_visit(node)


def adapt(source, stage, index):
    result = ast.unparse(ast.fix_missing_locations(CellAdapter().visit(ast.parse(source))))
    result = result.replace("plt.show()", f"show_and_save({stage!r}, {index}, globals())")
    if stage == "prep" and index == 7:
        audit_before = '''
original_cross_validate = cross_validate
def cross_validate_with_audit(*args, **kwargs):
    global environment_fold_AP
    scores = original_cross_validate(*args, **kwargs)
    if include_migration and not log_money and class_weight is None:
        environment_fold_AP = scores["test_AP"].copy()
    return scores
cross_validate = cross_validate_with_audit
'''
        audit_after = f'''
cross_validate = original_cross_validate
reference_AP = np.array({PREPROCESSING_ENVIRONMENT_AP!r})
assert np.array_equal(environment_fold_AP, reference_AP)
environment_check = pd.DataFrame({{"fold": range(1, 6), "new_AP": environment_fold_AP,
                                  "original_02_current_environment_AP": reference_AP}})
environment_check.to_csv(results_dir / "preprocessing_environment_check.csv", index=False)
print("migration=keep; money=raw; class_weight=none")
for fold, value in enumerate(environment_fold_AP, start=1):
    print(f"Fold {{fold}} AP: {{float(value)!r}}")
print("Mean (numpy.mean):", repr(float(np.mean(environment_fold_AP))))
print("SD (numpy.std, ddof=0):", repr(float(np.std(environment_fold_AP, ddof=0))))
print("Original 02 / new notebook fold AP: exact match")
'''
        result = audit_before + result + audit_after
    if stage == "size" and index == 4:
        result += "\n_original_checkpoint = checkpoint\ndef checkpoint():\n    _original_checkpoint()\n    if records:\n        verify_table(pd.DataFrame(records), 'trainsize_runs.csv', partial=True)\n"
    return result


def stage_cells(stage, indices=None, replacements=None):
    result = []
    replacements = {} if replacements is None else replacements
    for index, cell in enumerate(SOURCES[stage]["cells"]):
        if indices is not None and index not in indices:
            continue
        if cell["cell_type"] == "markdown":
            first = "".join(cell["source"]).strip().splitlines()
            if first and first[0].startswith("#"):
                heading = first[0].lstrip("# ")
                if "Conclusion" not in heading and heading not in {"Decision notes", "Notes and observations"}:
                    result.append(markdown(f"### {stage.upper()}: {heading}"))
            continue
        source = replacements.get(index, text(stage, index))
        body = adapt(source, stage, index)
        assert "'''" not in body
        result.append(code(f"run_stage_cell({stage!r}, r'''\n{body}\n''')"))
    return result


def start(number, title, refs):
    return [markdown(f"# {title}\n\nRun from the extracted submission folder. All data and outputs stay in this folder."),
            code(BOOTSTRAP), markdown("## Shared helper code\n\nGenerated automatically from the project's three helper modules."),
            code(shared_code(notebook_references(number, refs))), markdown("## Download and load data"),
            code("dataset_preview = load_local_df()\nassert dataset_preview.shape == (215_574, 41)\nprint(f'Adult rows: {len(dataset_preview):,}; columns: {dataset_preview.shape[1]}')")]


def write_notebook(number, cells):
    for index, cell in enumerate(cells, start=1):
        cell["id"] = f"final-{number}-{index:03d}"
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "<final notebook>", "exec")
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                               "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    path = DEST / NAMES[number]
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n")
    print(f"Built {path}")


INITIAL_TIMES = r'''
from itertools import combinations
K_VALUES = [5, 10, 15, 17, 20, 25, 33]
MODELS = list(MODEL_SPECS)
TIME_COLUMNS = ["MI_seconds_mean", "preprocessing_seconds_mean", "fit_seconds_mean", "predict_seconds_mean"]
initial_cv = pd.concat([SCOPES["rf"]["summary"], SCOPES["lr"]["summary"]], ignore_index=True)
initial_times = initial_cv[["model", "k"] + TIME_COLUMNS].copy()
initial_times["total_with_MI_seconds_mean"] = initial_times[TIME_COLUMNS].sum(axis=1)
initial_times["total_without_MI_seconds_mean"] = initial_times[TIME_COLUMNS[1:]].sum(axis=1)
baseline = initial_times.loc[initial_times.k == 33].set_index("model").total_with_MI_seconds_mean
initial_times["relative_to_k33"] = initial_times.total_with_MI_seconds_mean / initial_times.model.map(baseline)
initial_times["relative_without_MI_to_k33"] = initial_times.total_without_MI_seconds_mean / initial_times.model.map(baseline)
initial_times.to_csv(RESULTS_DIR / "summary_initial_cv_times.csv", index=False)
display(initial_times.round(6))
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, model in zip(axes.flat, MODELS):
    group = initial_times.loc[initial_times.model == model]
    ax.plot(group.k, group.total_with_MI_seconds_mean, "o-", label="including MI")
    ax.plot(group.k, group.total_without_MI_seconds_mean, "s-", label="excluding MI")
    ax.set(title=model, xlabel="features", ylabel="seconds per fold", xticks=K_VALUES)
    ax.legend()
    ax.grid(alpha=0.3)
fig.tight_layout()
save_figure(fig, "classification_total_times.png")
plt.show()
assert len(initial_times) == 28
'''

TIMING_REPEATS = r'''
timing_data = load_training_data(ROOT)
timing_repeat_folds = []
for repetition in [1, 2]:
    print(f"No-removal timing repetition {repetition}/2", flush=True)
    timing_run = run_outlier_cv(timing_data, None, None, "No removal")
    assert timing_run["warnings"].empty
    timing_repeat_folds.append(timing_run["folds"].assign(repetition=repetition))
timing_fields = ["model", "fit_seconds_mean", "predict_seconds_mean"]
first, second = [summarize_outlier_results(frame) for frame in timing_repeat_folds]
timing_variation = first[timing_fields].merge(second[timing_fields], on="model", suffixes=("_repeat1", "_repeat2"), validate="one_to_one")
for metric in ["fit", "predict"]:
    timing_variation[f"{metric}_difference_pct_vs_repeat1"] = (
        timing_variation[f"{metric}_seconds_mean_repeat2"] / timing_variation[f"{metric}_seconds_mean_repeat1"] - 1) * 100
timing_variation.to_csv(RESULTS_DIR / "summary_no_removal_timing.csv", index=False)
display(timing_variation.round(6))
'''

CLASSIFICATION_FIGURES = r'''
from sklearn.metrics import roc_curve, confusion_matrix, ConfusionMatrixDisplay
from matplotlib.gridspec import GridSpec
ratio = SCOPES["size"]["ratio"]
fig, ax = plt.subplots(figsize=(9, 5.5))
for model in MODELS:
    group = ratio.loc[ratio.model == model].sort_values("N")
    mean = group.total_ratio_mean.to_numpy()
    ax.errorbar(group.N, mean, yerr=[mean - group.total_ratio_min.to_numpy(), group.total_ratio_max.to_numpy() - mean],
                marker="o", capsize=4, label=model)
ax.axhline(1, color="black", linestyle="--", linewidth=1)
ax.set(xscale="log", xlabel="training rows", ylabel="total time: 17 / 33")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
save_figure(fig, "fig1_time_ratio.png")
plt.show()

fig = plt.figure(figsize=(14, 8))
grid = GridSpec(2, 4, figure=fig, width_ratios=[1.1, 1.1, 1, 1], hspace=0.6, wspace=0.6)
roc_ax = fig.add_subplot(grid[:, :2])
test_rows = []
for index, model in enumerate(MODELS):
    scope = SCOPES["rf" if model in ("Random Forest", "GaussianNB") else "lr"]
    probability, predicted = scope["final_predictions"][model]
    truth = scope["y_test"]
    fpr, tpr, _ = roc_curve(truth, probability)
    auc = roc_auc_score(truth, probability)
    roc_ax.plot(fpr, tpr, label=f"{model} (AUC {auc:.4f})")
    ax = fig.add_subplot(grid[index // 2, 2 + index % 2])
    matrix = confusion_matrix(truth, predicted, labels=[0, 1])
    ConfusionMatrixDisplay(matrix, display_labels=[0, 1]).plot(ax=ax, colorbar=False, values_format="d")
    ax.set_title(model)
    test_rows.append({"model": model, **classification_metrics(truth, probability)})
roc_ax.plot([0, 1], [0, 1], "k--", linewidth=1)
roc_ax.set(xlabel="false positive rate", ylabel="true positive rate", title="Test ROC")
roc_ax.legend(loc="lower right")
roc_ax.grid(alpha=0.3)
fig.subplots_adjust(left=0.055, right=0.98, bottom=0.08, top=0.94)
save_figure(fig, "fig2_roc_confusion.png")
plt.show()
all_test_metrics = pd.DataFrame(test_rows)
all_test_metrics.to_csv(RESULTS_DIR / "classification_test_metrics.csv", index=False)
verify_table(all_test_metrics.loc[all_test_metrics.model.isin(["Random Forest", "GaussianNB"])], "rf_confusion_reference")
'''

CLASSIFICATION_REPORT = r'''
for stage in ["rf", "lr"]:
    scope = SCOPES[stage]
    for _, row in scope["best_tuning"].iterrows():
        number("classification", "selected features", row.model, "best CV", "k", int(row.k), "initial CV AP selection")
        number("classification", "best parameters", row.model, "best CV", "params", row.params, "grid search")
    initial_chosen = scope["summary"].loc[scope["summary"].apply(lambda r: r.k == scope["chosen_k"][r.model], axis=1)]
    report_frame(initial_chosen, "classification initial", ["AP_mean", "F1_mean"], ["k"], source="initial five-fold CV")
    report_frame(scope["best_tuning"], "classification tuned", ["AP_mean", "F1_mean"], ["k"], source="grid search five-fold CV")
    report_frame(scope["test_summary"], "test timing", ["MI_seconds", "preprocessing_seconds", "fit_seconds", "predict_seconds"], ["k"], source="full-training refit and one test prediction")
report_frame(all_test_metrics, "test", METRICS, source="one stored test prediction per model")
selected_cv = initial_cv.loc[initial_cv.k.isin([17, 33])].merge(initial_times[["model", "k", "total_with_MI_seconds_mean"]], on=["model", "k"], validate="one_to_one")
report_frame(selected_cv, "initial CV", ["AP_mean", "total_with_MI_seconds_mean"], ["k"], source="initial five-fold CV")
report_frame(SCOPES["summary_class"]["jaccard_summary"], "MI stability", ["Jaccard_mean"], ["k"], source="pairwise fold feature sets")
report_frame(SCOPES["size"]["ratio"], "training size", ["total_ratio_mean", "total_ratio_min", "total_ratio_max"], ["N"], source="paired seed ratios including MI")
report_frame(SCOPES["size"]["mi_summary"], "training size MI", ["MI_seconds_mean", "MI_seconds_min", "MI_seconds_max"], ["N"], source="one MI calculation per sample")
assert len(initial_cv) == 28 and len(all_test_metrics) == 4
assert len(SCOPES["size"]["runs"]) == 120
assert SCOPES["rf"]["chosen_k"] == {"GaussianNB": 5, "Random Forest": 33}
assert SCOPES["lr"]["chosen_k"] == {"Logistic Regression": 17, "k-NN": 17}
verify_saved_outputs()
finish(2)
'''

CLUSTER_FIGURES = r'''
km, ward = SCOPES["km"], SCOPES["ward"]
lof, iforest = SCOPES["lof"], SCOPES["iforest"]
assert ward["COMMON_K"] == km["COMMON_K"] == 4
assert np.array_equal(km["X_cluster"].index, ward["X_cluster"].index)
assert np.array_equal(km["Z_cluster"], ward["Z_cluster"])
coordinates = km["coordinates"]
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
for ax, title, labels in [(axes[0, 0], "K-Means: k=4", km["assignments"][4]),
                          (axes[0, 1], "Ward: k=4", ward["ward_assignments"][4])]:
    points = ax.scatter(coordinates[:, 0], coordinates[:, 1], c=labels, cmap=plt.get_cmap("tab10", 4), s=5, alpha=0.6, vmin=-0.5, vmax=3.5)
    fig.colorbar(points, ax=ax, ticks=range(4), label="cluster")
    ax.set(title=title, xlabel="PC1", ylabel="PC2")
projection = lof["coordinates"]
lof_first = lof["runs"]["LOF 5%"]["first_fold"]
if_first = iforest["runs"]["Isolation Forest 5%"]["first_fold"]
assert np.array_equal(lof_first["row_index"], if_first["row_index"])
assert (lof_first["Z"] != if_first["Z"]).nnz == 0
for ax, title, first in [(axes[1, 0], "LOF: 5%, fold 1 training", lof_first),
                         (axes[1, 1], "Isolation Forest: 5%, fold 1 training", if_first)]:
    mask = first["removed"]
    ax.scatter(projection[~mask, 0], projection[~mask, 1], s=4, alpha=0.3, label="retained", color="steelblue")
    ax.scatter(projection[mask, 0], projection[mask, 1], s=12, alpha=0.7, marker="x", label="removed", color="crimson")
    ax.set(title=title, xlabel="PC1", ylabel="PC2")
    ax.legend()
fig.tight_layout()
save_figure(fig, "fig3_clusters_outliers.png")
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, metric in zip(axes, ["Silhouette", "Calinski_Harabasz", "Davies_Bouldin"]):
    for method, frame in [("K-Means", km["scores"]), ("Ward", ward["ward_scores"])]:
        ax.plot(frame.k, frame[metric], "o-", label=method)
    ax.set(title=metric.replace("_", " "), xlabel="clusters", ylabel=metric.replace("_", " "), xticks=range(2, 11))
    ax.legend()
    ax.grid(alpha=0.3)
fig.tight_layout()
save_figure(fig, "fig4_cluster_scores.png")
plt.show()

overlap_rows = []
for contamination in [0.01, 0.05]:
    left_condition = f"LOF {int(contamination * 100)}%"
    right_condition = f"Isolation Forest {int(contamination * 100)}%"
    for fold in range(1, 6):
        left = set(lof["members"].loc[(lof["members"].condition == left_condition) & (lof["members"].fold == fold), "row_index"])
        right = set(iforest["members"].loc[(iforest["members"].condition == right_condition) & (iforest["members"].fold == fold), "row_index"])
        overlap_rows.append({"contamination": contamination, "fold": fold, "lof_removed": len(left),
                             "iforest_removed": len(right), "intersection_count": len(left & right), "union_count": len(left | right)})
outlier_overlap = pd.DataFrame(overlap_rows)
outlier_overlap.to_csv(RESULTS_DIR / "outlier_removed_overlap.csv", index=False)
display(outlier_overlap)
'''

CLUSTER_REPORT = r'''
cluster_summary = SCOPES["summary_cluster"]
for method, frame in [("K-Means", km["best_k"]), ("Ward", ward["ward_best_k"])]:
    for _, row in frame.iterrows():
        number("clustering", "optimal k", method, row.metric, "k", int(row.k), "clustering scores k=2..10")
        number("clustering", "optimal score", method, row.metric, row.metric, row.value, "clustering scores k=2..10")
number("clustering", "common k", "K-Means; Ward", "top-three Silhouette overlap", "k", ward["COMMON_K"], "smallest common top-three k")
numeric = cluster_summary["cluster_numeric"]
report_frame(numeric, "cluster k=4", ["count", "high_income_rate"] + [f"{column}_mean" for column in NUMERIC_COLUMNS], ["k", "cluster"], model_column="method", source="cluster assignments and original training features")
purity_range = cluster_summary["purity"].groupby("method").purity.agg(["min", "max"]).reset_index()
report_frame(purity_range, "purity", ["min", "max"], model_column="method", source="cluster purity k=2..10")
number("clustering", "single cluster purity", "", "10,000 rows", "purity", cluster_summary["purity_baseline"], "majority income class")
for stage in ["lof", "iforest"]:
    scope = SCOPES[stage]
    report_frame(scope["removals"], "outlier removals", ["removed_count", "removed_fraction", "training_high_income_rate", "removed_high_income_rate"], ["condition", "fold"], source=stage + " training-only detector")
    report_frame(scope["money"].loc[scope["money"].group == "removed"], "removed money", ["mean"], ["condition", "fold", "feature"], source=stage + " removed training rows")
    report_frame(scope["paired_summary"], "outlier AP change", ["AP_difference_mean", "AP_difference_sd"], ["condition"], source="paired fold differences: " + stage)
    report_frame(scope["removals"], "detector timing", ["detector_preprocessing_seconds", "detector_fit_seconds"], ["condition", "fold"], source=stage + " fit_predict")
report_frame(outlier_overlap, "shared removals", ["intersection_count"], ["contamination", "fold"], source="intersection of training-row IDs")
assert len(km["membership"]) == len(ward["membership"]) == 10_000
assert len(lof["fold_results"]) == len(iforest["fold_results"]) == 60
assert len(cluster_summary["purity"]) == 18 and len(outlier_overlap) == 10
verify_saved_outputs()
finish(3)
'''


def main():
    DEST.mkdir(exist_ok=True)
    refs = references()
    first = start(1, "EDA and preprocessing", refs)
    first += stage_cells("eda")
    first += stage_cells("prep")
    first += [markdown("## Same-environment verification\n\nAn unchanged temporary copy of notebook 02 and this notebook returned identical fold AP in the current environment, so the saved-output difference is treated as an environment difference and rounded 02/03 references allow ±0.0001. For migration=keep, money=raw, class_weight=none, both returned fold AP=[0.6138426915714859, 0.6009390811566978, 0.5958167611627746, 0.5998595090884562, 0.6117266974678451], mean=0.6044369480894519, and SD=0.007058386501000892 (numpy.std, ddof=0; square root of the mean squared deviation from the mean).")]
    first += [markdown("## Report numbers and checks"), code(r'''
prep = SCOPES["prep"]
verify_table(prep["comparison"].reset_index(drop=True), "preprocessing_reference")
number("data", "adult rows", "", "age >= 18", "rows", len(dataset_preview), "UCI adult filtering")
number("data", "original predictors", "", "before feature exclusions", "features", dataset_preview.shape[1] - 1, "prepared dataset")
number("data", "baseline predictors", "", "migration excluded", "features", 33, "select_features")
_, income = prepare_xy(dataset_preview)
number("data", "high income", "", "all adults", "rate", income.mean(), "prepare_xy")
for row in prep["feature_counts"]:
    number("preprocessing", "encoded columns", "", row["migration"], "onehot_output_columns", row["onehot_output_columns"], "training-only fitted preprocessor")
report_frame(prep["comparison"], "preprocessing", ["AP_mean", "AP_sd", "ROC_AUC_mean"], ["migration", "money", "class_weight"], source="preprocessing five-fold CV")
assert len(prep["comparison"]) == 8
finish(1)
''')]
    write_notebook(1, first)

    second = start(2, "Classification and feature selection", refs)
    second += stage_cells("rf")
    second += [code('verify_table(SCOPES["rf"]["summary"], "rf_initial_reference")\nverify_table(SCOPES["rf"]["tuning_summary"], "rf_tuning_reference")\nverify_table(SCOPES["rf"]["test_summary"], "rf_test_reference")')]
    second += [markdown("## Logistic Regression convergence policy\n\nLR starts at max_iter=100. C=10 starts at 200 because an earlier k=33 run did not converge at 100. Unresolved convergence doubles the limit and retries. The training-size experiment starts at 100 for C=0.1 and records all attempts.")]
    second += stage_cells("lr")
    second += [code("verify_saved_outputs()")]
    second += [markdown("## Total feature-selection cost"), code(INITIAL_TIMES)]
    second += [markdown("## Timing variation\n\nTwo repeated no-removal CV runs use identical settings. Timing differences are measured on this machine."), code(TIMING_REPEATS)]
    mi = text("summary", 8).replace('pd.read_csv(results_dir / "lr_knn_cv_folds.csv")', 'SCOPES["lr"]["fold_results"].copy()').replace('pd.read_csv(results_dir / "knn_final_mi.csv")', 'SCOPES["lr"]["ranking"].copy()')
    second += [markdown("## MI rank stability"), code("new_scope('summary_class').update(combinations=combinations, K_VALUES=K_VALUES)\nrun_stage_cell('summary_class', " + repr(adapt(mi, "summary_class", 8)) + ")")]
    second += [code("verify_saved_outputs()")]
    second += stage_cells("size")
    second += [markdown("## Report figures"), code(CLASSIFICATION_FIGURES), markdown("## Report numbers and checks"), code(CLASSIFICATION_REPORT)]
    write_notebook(2, second)

    third = start(3, "Clustering and outlier detection", refs)
    third += stage_cells("km")
    third += [code("verify_saved_outputs()")]
    ward6 = text("ward", 6)
    ward6 = 'K_VALUES = list(range(2, 11))\nkmeans_scores = SCOPES["km"]["scores"].copy()\nkmeans_assignments = SCOPES["km"]["membership"].copy()\nkmeans_sample_info = SCOPES["km"]["sample_info"].copy()\n' + ward6[ward6.index('assert kmeans_scores["k"]'):]
    ward10 = text("ward", 10).replace('pd.read_csv(results_dir / "kmeans_cluster_profiles.csv")', 'SCOPES["km"]["profiles"].copy()')
    third += stage_cells("ward", replacements={6: ward6, 10: ward10})
    third += [code("verify_saved_outputs()")]
    third += stage_cells("lof")
    third += [code("verify_saved_outputs()")]
    forest4 = text("iforest", 4).replace('pd.read_csv(results_dir / "lof_cv_folds.csv")', 'SCOPES["lof"]["fold_results"].copy()')
    third += stage_cells("iforest", replacements={4: forest4})
    third += [code("verify_saved_outputs()")]
    cluster = text("summary", 10).replace('pd.read_csv(results_dir / "kmeans_assignments.csv")', 'SCOPES["km"]["membership"].copy()').replace('pd.read_csv(results_dir / "ward_assignments.csv")', 'SCOPES["ward"]["membership"].copy()')
    third += [markdown("## Cluster contents and purity"), code('scope = new_scope("summary_cluster")\nscope["full_mi"] = rank_features_by_mi(SCOPES["km"]["data"].X_train, SCOPES["km"]["data"].y_train)\nrun_stage_cell("summary_cluster", ' + repr(adapt(cluster, "summary_cluster", 10)) + ')\nrun_stage_cell("summary_cluster", ' + repr(adapt(text("summary", 12), "summary_cluster", 12)) + ')')]
    third += [markdown("## Report figures"), code(CLUSTER_FIGURES), markdown("## Report numbers and checks"), code(CLUSTER_REPORT)]
    write_notebook(3, third)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEST,
                        help="Output directory (default: final_submission/).")
    DEST = parser.parse_args().output_dir
    main()
