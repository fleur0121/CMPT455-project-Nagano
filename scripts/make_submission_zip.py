"""Package the README, three executed notebooks, and Python helper sources."""

from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "final_submission"
FILES = ["README.md", "1_eda_preprocessing.ipynb",
         "2_classification_feature_selection.ipynb", "3_clustering_outliers.ipynb"]
MAX_ZIP_BYTES = 20_000_000


def submission_files(source):
    """Return the strict source whitelist and reject symlinked inputs."""
    helpers = source / "helpers"
    assert helpers.is_dir() and not helpers.is_symlink(), "helpers/ is required"
    python_files = sorted(
        path.relative_to(source).as_posix() for path in helpers.rglob("*.py")
        if path.is_file()
        and not any(part in {"__pycache__", "data", "outputs"}
                    or part.startswith("kernel-ipc-")
                    for part in path.relative_to(helpers).parts)
    )
    assert "helpers/__init__.py" in python_files, "helpers/__init__.py is required"
    names = FILES + python_files
    for name in names:
        path = source / name
        assert path.is_file(), name
        relative = path.relative_to(source)
        assert not any((source / Path(*relative.parts[:i])).is_symlink()
                       for i in range(1, len(relative.parts) + 1)), name
    return names


def validate_notebooks(source):
    """Require sequential execution counts and no saved error outputs."""
    for name in FILES:
        if name.endswith(".ipynb"):
            notebook = json.loads((source / name).read_text(encoding="utf-8"))
            cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
            assert [cell["execution_count"] for cell in cells] == list(range(1, len(cells) + 1)), name
            assert not any(output["output_type"] == "error" for cell in cells for output in cell["outputs"]), name


def main():
    names = submission_files(SOURCE)
    validate_notebooks(SOURCE)
    # Validate the complete archive and size before replacing a previous ZIP.
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(SOURCE / name, arcname=name)
    assert buffer.tell() <= MAX_ZIP_BYTES, "ZIP exceeds the 20,000 KB limit"
    buffer.seek(0)
    with ZipFile(buffer) as archive:
        assert archive.namelist() == names
        assert archive.testzip() is None, "ZIP integrity check failed"
    destination = ROOT / "final_submission_Nagano.zip"
    destination.write_bytes(buffer.getvalue())
    print(destination)
    print(f"{len(names)} files; {len(buffer.getvalue()):,} bytes (limit {MAX_ZIP_BYTES:,})")
    print("\n".join(names))


if __name__ == "__main__":
    main()
