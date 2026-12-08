# CMPT 455: Census-Income experiments

**Team Nagano** · Kentaro Yamada and Fuka Nagata  
**Course:** CMPT 455

We use the [UCI Census-Income (KDD) dataset](https://archive.ics.uci.edu/dataset/117/census+income+kdd) to study income classification. We compare the predictive performance and runtime of four classifiers, examine how feature selection and training-set size affect the results, and use clustering and outlier detection to explore the data.

## Final submission

The final notebooks and their shared Python code are in [`final_submission/`](final_submission/). Run the notebooks in order 1 → 2 → 3 to follow the analysis. Each notebook can also run independently.

| Notebook | Purpose |
|---|---|
| [1. EDA and preprocessing](final_submission/1_eda_preprocessing.ipynb) | Explore the dataset, compare preprocessing choices, rank features by mutual information, and examine the principal components. |
| [2. Classification and feature selection](final_submission/2_classification_feature_selection.ipynb) | Compare four classifiers, tune their hyperparameters, evaluate test performance, and examine feature selection and training-set size. |
| [3. Clustering and outlier detection](final_submission/3_clustering_outliers.ipynb) | Compare K-Means and Ward clustering, examine cluster profiles and purity, and evaluate the effect of removing outliers detected by LOF or Isolation Forest. |

For Google Colab commands, package versions, data download instructions, measured runtimes, and output files, see the [final submission README](final_submission/README.md).

## Repository layout

```text
README.md
final_submission/
  README.md
  1_eda_preprocessing.ipynb
  2_classification_feature_selection.ipynb
  3_clustering_outliers.ipynb
  helpers/
  outputs/  # Created when the notebooks run
archive/
  README.md
  code/
  results/
  phase2_submission/
```

The notebooks use shared Python modules in `final_submission/helpers/` and write result CSVs and figures to `final_submission/outputs/`.

## Earlier project work

The [`archive/`](archive/) folder contains earlier code, experiment results, and the previous EDA and preprocessing submission. See the [archive README](archive/README.md) for its layout and tools.