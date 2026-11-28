# CMPT455-project-Nagano

Team: Nagano  
Members: Kentaro Yamada and Fuka Nagata  
Course: CMPT 455

## Final submission

The final submission is in `final_submission/`:

- `1_eda_preprocessing.ipynb`: EDA, preprocessing comparisons, MI ranking, and PCA.
- `2_classification_feature_selection.ipynb`: classification, feature selection, training-size experiments, and MI stability.
- `3_clustering_outliers.ipynb`: K-Means, Ward clustering, LOF, Isolation Forest, cluster profiles, and purity.

See [final_submission/README.md](final_submission/README.md) for dependencies, data download, and execution instructions.

## Layout

```text
README.md
final_submission/
src/
scripts/
  build_final_notebooks.py
  make_submission_zip.py
requirements.txt
.gitignore
archive/
  README.md
  notebooks/
  results/
  scripts/
  submission/
```

## Build the submission ZIP

```bash
python scripts/make_submission_zip.py
```

This creates `final_submission_Nagano.zip` containing the submission `README.md` and the three `.ipynb` files only. Data and generated outputs are excluded. The ZIP is ignored by Git.

## Rebuild the final notebooks

```bash
python scripts/build_final_notebooks.py
```

The generator reads `src/`, `archive/notebooks/`, and `archive/results/`. Its default output directory is `final_submission/`; rebuilding clears saved notebook outputs. To generate a separate copy, use `--output-dir /tmp/nagano-notebooks`.

## Archive

`archive/` preserves the earlier EDA and preprocessing submission, individual experiment notebooks, results, and generation scripts. See [archive/README.md](archive/README.md) for the historical notebook descriptions.
