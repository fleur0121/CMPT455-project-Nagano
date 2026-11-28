# CMPT 455: Census-Income experiments

Repository: https://github.com/fleur0121/CMPT455-project-Nagano

Run the notebooks in order 1 → 2 → 3. Each notebook also runs independently and downloads its own missing data. Start a fresh Python kernel and run every cell in order. The working directory must be the folder containing these notebooks.

- `1_eda_preprocessing.ipynb`: EDA, preprocessing comparisons, MI ranking, and PCA. Allow approximately 30 seconds, plus the first download.
- `2_classification_feature_selection.ipynb`: four classifiers, feature-count CV, grid search, full-training refits and test evaluation, MI stability, and training-size experiments. Allow approximately 45 minutes.
- `3_clustering_outliers.ipynb`: K-Means, Ward clustering, common-k profiles and purity, LOF, Isolation Forest, and paired validation comparisons. Allow approximately 10 minutes.

Observed times were 21.72, 2463.84, and 518.63 seconds, respectively, with no Sleep or DarkWake during the final sequential execution. Times depend on the machine. All experiments limit native threads to one. RF and k-NN use `n_jobs=1`. The training-size experiment records LR convergence warnings and doubles `max_iter` when needed; it retains the resolved attempts in CSV outputs.

## Data

UCI Census-Income (KDD): https://archive.ics.uci.edu/dataset/117/census+income+kdd

Archive: https://archive.ics.uci.edu/static/public/117/census%2Bincome%2Bkdd.zip

The first run requires internet access. Missing data are downloaded automatically into `data/raw/`; adult rows are written to `data/processed/census_income_adults.csv`. The dataset is excluded from the ZIP. Both UCI source files are combined, adults aged at least 18 are retained, and instance weights are removed before the fixed project split.

## Packages

The project requirements are `pandas>=2.0`, `numpy>=1.26`, `matplotlib>=3.9`, `nbformat>=5.10`, `nbclient>=0.10`, `scikit-learn>=1.4`, `scipy>=1.11`, and `lxml`. These notebooks also require `threadpoolctl`, `certifi`, and an IPython kernel.

The tested environment uses Python 3.13.3, pandas 3.1.1, numpy 2.5.4, matplotlib 3.11.2, scikit-learn 1.9.1, scipy 1.18.1, nbformat 5.11.1, nbclient 0.11.0, lxml 6.1.3, threadpoolctl 3.8.0, certifi 2026.11.20, and ipykernel 7.4.0. Each notebook prints its Python and core package versions.

For Google Colab, upload the notebook and use Python 3. Install the packages in a separate setup cell before restarting the runtime and running the notebook:

```python
%pip install pandas==3.1.1 numpy==2.5.4 matplotlib==3.11.2 scikit-learn==1.9.1 scipy==1.18.1 nbformat==5.11.1 nbclient==0.11.0 lxml==6.1.3 threadpoolctl==3.8.0 certifi==2026.11.20
```

Upload or extract the three notebooks into one folder and use `%cd /content/<folder>` before running. No repository checkout or helper files are required. For Kaggle, enable internet access and use a writable working folder containing the notebook. Exact numerical reproduction requires the tested package versions.

## Outputs

Each notebook creates its own CSV results in `outputs/results/` and figures at 220 dpi in `outputs/figures/`. No notebook reads another notebook's CSV files. `report_numbers_1.csv`, `report_numbers_2.csv`, and `report_numbers_3.csv` contain the report values with calculation sources. `execution_*.csv` records total times and package versions. Embedded historical references verify non-time results. Saved tables from notebooks 02 and 03 have four decimal places; these rounded references allow a difference of one final digit (0.0001). CSV references use exact non-time comparisons.

The four report figures are `fig1_time_ratio.png` (training-size time ratios), `fig2_roc_confusion.png` (test ROC and confusion matrices), `fig3_clusters_outliers.png` (shared PCA projections), and `fig4_cluster_scores.png` (clustering scores). Timing tables use the current execution and can vary between runs.

The ZIP contains only this README and the three executed notebooks. Data and generated outputs are excluded.
