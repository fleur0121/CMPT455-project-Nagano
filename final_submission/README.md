# CMPT 455: Census-Income experiments

**Team Nagano** · Kentaro Yamada and Fuka Nagata  
[GitHub repository](https://github.com/fleur0121/CMPT455-project-Nagano)

## Notebooks and runtime

Run the notebooks in order 1 → 2 → 3 to follow the analysis. Each notebook can also run independently. Start each notebook with a fresh Python kernel, use the folder containing the notebooks and `helpers/` as the working directory, and run all cells from top to bottom.

| Notebook | Purpose | Measured runtime on our Mac |
|---|---|---:|
| `1_eda_preprocessing.ipynb` | Explore the data, compare preprocessing choices, rank features by mutual information (MI), and examine the principal components. | 26.48 seconds, excluding the first download |
| `2_classification_feature_selection.ipynb` | Compare four classifiers, evaluate feature counts with cross-validation, tune hyperparameters, and evaluate the final models on the test set. Examine MI ranking stability and the effect of training-set size. | 42 min 39.15 sec |
| `3_clustering_outliers.ipynb` | Compare K-Means and Ward clustering at a common number of clusters, examine cluster profiles and purity, and test how removing outliers detected by LOF or Isolation Forest affects classification. | 8 min 55.73 sec |

We measured the individual runtimes by running the notebooks sequentially on the same Mac. **Running all three notebooks in our Google Colab environment took about 4 hours in total.** Runtime depends on the environment.

All experiments limit native threads to one. Random Forest and k-NN also use `n_jobs=1`. The training-size experiment records logistic regression convergence warnings, doubles `max_iter` when needed, and saves the fit attempts to CSV.

## Running in Google Colab

1. Open a new Colab notebook with a Python 3 runtime. Click the folder icon in the left sidebar to open **Files**. Upload `final_submission.zip` and wait for the upload to finish. This single upload provides all three notebooks and their helper files.

2. To use the package versions from our reference environment, run the following command in a setup cell. Restart the runtime after installation finishes.

   ```python
   %pip install pandas==3.1.1 numpy==2.5.4 matplotlib==3.11.2 scikit-learn==1.9.1 scipy==1.18.1 nbformat==5.11.1 nbclient==0.11.0 lxml==6.1.3 threadpoolctl==3.8.0 certifi==2026.11.20 ipykernel==7.4.0
   ```

3. In a new cell, extract the ZIP and move into the submission folder.

   ```python
   !unzip -q -o /content/final_submission.zip -d /content/test_run
   %cd /content/test_run/final_submission
   ```

4. Run the following three commands in order, **one per cell**. Wait for each command to finish before starting the next one.

   **Notebook 1 — EDA and preprocessing**

   ```python
   !jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir=/tmp 1_eda_preprocessing.ipynb
   ```

   **Notebook 2 — Classification and feature selection**

   ```python
   !jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir=/tmp 2_classification_feature_selection.ipynb
   ```

   **Notebook 3 — Clustering and outlier detection**

   ```python
   !jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir=/tmp 3_clustering_outliers.ipynb
   ```

Each successful run ends with a line beginning with `[NbConvertApp] Writing` and saves the executed notebook in `/tmp/`. The experiment CSVs and figures are saved under `/content/test_run/final_submission/outputs/`.

## Running locally or on Kaggle

Extract the submission to a writable folder and keep `helpers/` beside the three notebooks. Open Jupyter from that folder, select a Python kernel, and run every cell in the chosen notebook. On Kaggle, enable internet access so the notebook can download missing data.

Our reference environment used Python 3.13.3 and the package versions listed in the Colab setup command. Each notebook prints its Python and core package versions. The project requires `pandas>=2.0`, `numpy>=1.26`, `matplotlib>=3.9`, `nbformat>=5.10`, `nbclient>=0.10`, `scikit-learn>=1.4`, `scipy>=1.11`, `lxml`, `threadpoolctl`, `certifi`, and an IPython kernel. The command-line workflow above also uses Jupyter nbconvert.

## Data

The notebooks use the [UCI Census-Income (KDD) dataset](https://archive.ics.uci.edu/dataset/117/census+income+kdd). If the source files are missing, the loader downloads the [UCI archive](https://archive.ics.uci.edu/static/public/117/census%2Bincome%2Bkdd.zip) and extracts `census-income.data` and `census-income.test` into `data/raw/`. This download requires internet access.

The loader combines the two source files, keeps adults aged 18 or older, and removes instance weights before applying the fixed project split. It writes the processed data to `data/processed/census_income_adults.csv`.

## Helper files

| File in `helpers/` | Purpose |
|---|---|
| `data.py` | Downloads the data, prepares adult records, and creates the fixed data splits. |
| `features.py` | Preprocesses features, ranks them by mutual information, and selects feature subsets. |
| `models.py` | Builds classifiers and handles cross-validation, tuning, and convergence warnings. |
| `evaluation.py` | Calculates metrics and exports report CSVs, execution metadata, and figures. |
| `eda.py` and `preprocessing_analysis.py` | Generate exploratory plots and run preprocessing and PCA comparisons. |
| `classification_analysis.py` | Generates classification plots, summaries, and report tables. |
| `training_size.py` | Runs paired training-size experiments. |
| `unsupervised.py` | Provides shared clustering and outlier-detection routines. |
| `unsupervised_analysis.py` | Runs the clustering and outlier analyses and summarizes their results. |
| `__init__.py` | Initializes the helper package. |

## Outputs

Each notebook computes its own results. A complete run produces 83 CSV files in `outputs/results/` and saves figures as 220 dpi PNGs in `outputs/figures/`.

- `report_numbers_1.csv`, `report_numbers_2.csv`, and `report_numbers_3.csv` contain the values used in the report. The columns are `section,item,model,condition,metric,value,source`. The `source` column identifies the calculation behind each value. Parameter dictionaries are stored as JSON with sorted keys.
- `execution_1.csv`, `execution_2.csv`, and `execution_3.csv` record notebook runtimes and package versions. Timing values reflect the current run.

| Report figure | Contents |
|---|---|
| `fig1_time_ratio.png` | Training-size time ratios |
| `fig2_roc_confusion.png` | Test-set ROC curves and confusion matrices |
| `fig3_clusters_outliers.png` | Clusters and outliers on shared PCA projections |
| `fig4_cluster_scores.png` | Clustering scores |