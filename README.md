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
  helpers/
src/
scripts/
  compare_outputs.py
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

This creates `final_submission_Nagano.zip` containing the submission `README.md` and the three executed `.ipynb` files, and `helpers/**/*.py` sources only. Data, generated outputs, Python caches, and kernel IPC files are excluded. Packaging checks sequential execution counts, saved errors, and the 20,000 KB compressed size cap. The ZIP is ignored by Git.

## Validate refactored outputs

Run the notebooks from `final_submission/` with the included `helpers/` package. The earlier notebook builder is retained under `archive/scripts/` for reference.

```bash
python scripts/compare_outputs.py
```

This external comparison checks `final_submission/outputs/results/` against the snapshot in `archive/final_outputs_before_refactor/results/` and writes `archive/refactor_comparison.csv`. Approved verification files and timing values are excluded; other numeric values use absolute tolerance `1e-9`. For incremental checks after each notebook, use `--files` to select filenames or prefixes and `--allow-missing` for outputs not yet generated. Final validation must omit `--allow-missing` and compare all files.

## Archive

`archive/` preserves the earlier EDA and preprocessing submission, individual experiment notebooks, results, and generation scripts. See [archive/README.md](archive/README.md) for the historical notebook descriptions.
