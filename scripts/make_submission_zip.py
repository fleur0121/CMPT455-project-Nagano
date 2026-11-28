"""Package only the three executed notebooks and submission README."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "final_submission"
FILES = ["README.md", "1_eda_preprocessing.ipynb",
         "2_classification_feature_selection.ipynb", "3_clustering_outliers.ipynb"]


def main():
    for name in FILES:
        assert (SOURCE / name).is_file(), name
        if name.endswith(".ipynb"):
            notebook = json.loads((SOURCE / name).read_text())
            cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
            assert [cell["execution_count"] for cell in cells] == list(range(1, len(cells) + 1)), name
            assert not any(output["output_type"] == "error" for cell in cells for output in cell["outputs"]), name
    destination = ROOT / "final_submission_Nagano.zip"
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(SOURCE / name, arcname=name)
    with ZipFile(destination) as archive:
        assert archive.namelist() == FILES
    print(destination)
    print("\n".join(FILES))


if __name__ == "__main__":
    main()
