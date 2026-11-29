# CMPT 455: Census-Income experiments

Repository: https://github.com/fleur0121/CMPT455-project-Nagano

Run the notebooks in order 1 → 2 → 3. Each notebook also runs independently and downloads its own missing data. Start a fresh Python kernel and run every cell in order. The working directory must be the folder containing these notebooks.

- `1_eda_preprocessing.ipynb`: EDA, preprocessing comparisons, MI ranking, and PCA. Measured runtime: 26.48 seconds, excluding the first download.
- `2_classification_feature_selection.ipynb`: four classifiers, feature-count CV, grid search, full-training refits and test evaluation, MI stability, and training-size experiments. Measured runtime: 2,559.15 seconds (42 minutes 39 seconds).
- `3_clustering_outliers.ipynb`: K-Means, Ward clustering, common-k profiles and purity, LOF, Isolation Forest, and paired validation comparisons. Measured runtime: 535.73 seconds (8 minutes 56 seconds).

These times were measured sequentially on the same Mac. Times depend on the machine. All experiments limit native threads to one. RF and k-NN use `n_jobs=1`. The training-size experiment records LR convergence warnings and doubles `max_iter` when needed; it retains the resolved attempts in CSV outputs.

## Data

UCI Census-Income (KDD): https://archive.ics.uci.edu/dataset/117/census+income+kdd

Archive: https://archive.ics.uci.edu/static/public/117/census%2Bincome%2Bkdd.zip

The first run requires internet access. Missing data are downloaded automatically into `data/raw/`; adult rows are written to `data/processed/census_income_adults.csv`. The dataset is excluded from the ZIP. Both UCI source files are combined, adults aged at least 18 are retained, and instance weights are removed before the fixed project split.

## Packages

The project requirements are `pandas>=2.0`, `numpy>=1.26`, `matplotlib>=3.9`, `nbformat>=5.10`, `nbclient>=0.10`, `scikit-learn>=1.4`, `scipy>=1.11`, and `lxml`. These notebooks also require `threadpoolctl`, `certifi`, and an IPython kernel.

The tested environment uses Python 3.13.3, pandas 3.1.1, numpy 2.5.4, matplotlib 3.11.2, scikit-learn 1.9.1, scipy 1.18.1, nbformat 5.11.1, nbclient 0.11.0, lxml 6.1.3, threadpoolctl 3.8.0, certifi 2026.11.20, and ipykernel 7.4.0. Each notebook prints its Python and core package versions.

For Google Colab, upload or extract the complete submission, including `helpers/`, and use Python 3. Install the packages in a separate setup cell before restarting the runtime and running the notebook:

```python
%pip install pandas==3.1.1 numpy==2.5.4 matplotlib==3.11.2 scikit-learn==1.9.1 scipy==1.18.1 nbformat==5.11.1 nbclient==0.11.0 lxml==6.1.3 threadpoolctl==3.8.0 certifi==2026.11.20 ipykernel==7.4.0
```

Keep the three notebooks and `helpers/` together in one folder and use `%cd /content/<folder>` before running. No repository checkout is required. For Kaggle, enable internet access and use a writable working folder containing the notebook and `helpers/`. Exact numerical reproduction requires the tested package versions.

## Helper package

Keep `helpers/` beside the notebooks; each notebook imports it directly. Each notebook loads the data and computes its own required results, so running notebook 1 or 2 is not a prerequisite for another notebook.

- `data.py`: automatic UCI download, adult-row preparation, and fixed training/validation splits.
- `features.py`: feature selection, preprocessing, and mutual-information ranking.
- `models.py`: classifier construction, cross-validation, tuning, and convergence handling.
- `evaluation.py`: metrics, reporter CSVs, execution metadata, and figure exports.
- `unsupervised.py`: reusable clustering and outlier routines.
- `eda.py` and `preprocessing_analysis.py`: exploratory plots and preprocessing/PCA comparisons.
- `classification_analysis.py`: classification plots, summaries, and report assembly.
- `training_size.py`: paired training-size experiments.
- `unsupervised_analysis.py`: clustering/outlier workflows, summaries, and report assembly.
- `__init__.py`: Python package initialization.

## Outputs

Each notebook creates its own CSV results in `outputs/results/` and figures at 220 dpi in `outputs/figures/`. No notebook reads another notebook's CSV files. `report_numbers_1.csv`, `report_numbers_2.csv`, and `report_numbers_3.csv` contain the report values with calculation sources. `execution_*.csv` records total times and package versions. Results filenames remain unchanged except that `verification_1.csv`, `verification_2.csv`, `verification_3.csv`, `preprocessing_environment_check.csv`, `lof_baseline_checks.csv`, and `iforest_baseline_checks.csv` are no longer generated. The complete run produces 83 result CSVs.

The reporter CSV schema is `section,item,model,condition,metric,value,source`: section and item identify the reported result; model and condition identify the experiment; metric names the quantity; value stores the scalar or JSON-serialized parameters; source identifies its calculation. Dictionary keys are sorted during JSON serialization. Figures are saved as 220 dpi PNGs suitable for report screenshots.

The four report figures are `fig1_time_ratio.png` (training-size time ratios), `fig2_roc_confusion.png` (test ROC and confusion matrices), `fig3_clusters_outliers.png` (shared PCA projections), and `fig4_cluster_scores.png` (clustering scores). Timing tables use the current execution and can vary between runs.

The ZIP contains only this README, the three executed notebooks, and Python sources under `helpers/`. Raw and processed data, generated outputs, Python caches, and kernel IPC files are excluded. The compressed ZIP must not exceed 20,000 KB (20,000,000 bytes).
