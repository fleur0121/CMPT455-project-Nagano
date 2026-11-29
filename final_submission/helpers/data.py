"""Download the Census-Income data and create fixed stratified training splits."""

from dataclasses import dataclass
from pathlib import Path
import io
import os
import tarfile
import zipfile
from urllib.request import Request, urlopen

import certifi
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .features import prepare_xy, select_features

DATASET_URL = "https://archive.ics.uci.edu/static/public/117/census%2Bincome%2Bkdd.zip"
COLUMNS = [
    "age",
    "class_of_worker",
    "detailed_industry_recode",
    "detailed_occupation_recode",
    "education",
    "wage_per_hour",
    "enroll_in_edu_inst_last_wk",
    "marital_stat",
    "major_industry_code",
    "major_occupation_code",
    "race",
    "hispanic_origin",
    "sex",
    "member_of_labor_union",
    "reason_for_unemployment",
    "full_or_part_time_employment_stat",
    "capital_gains",
    "capital_losses",
    "dividends_from_stocks",
    "tax_filer_stat",
    "region_of_previous_residence",
    "state_of_previous_residence",
    "detailed_household_and_family_stat",
    "detailed_household_summary_in_household",
    "instance_weight",
    "migration_code_change_in_msa",
    "migration_code_change_in_reg",
    "migration_code_move_within_reg",
    "live_in_this_house_1_year_ago",
    "migration_prev_res_in_sunbelt",
    "num_persons_worked_for_employer",
    "family_members_under_18",
    "country_of_birth_father",
    "country_of_birth_mother",
    "country_of_birth_self",
    "citizenship",
    "own_business_or_self_employed",
    "fill_inc_questionnaire_for_veterans_admin",
    "veterans_benefits",
    "weeks_worked_in_year",
    "year",
    "income_class",
]
RAW_FILES = ("census-income.data", "census-income.test")


@dataclass
class TrainingData:
    """Hold the full training split, development sample, and five CV folds."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_dev: pd.DataFrame
    y_dev: pd.Series
    folds: list


@dataclass
class ClassificationData(TrainingData):
    """Add full predictors, labels, and the untouched test split to TrainingData."""

    X: pd.DataFrame
    y: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def download_raw_files(root):
    """Download and extract the two UCI source files under root/data/raw."""
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    raw_dir = Path(root) / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive_path = raw_dir / "census-income-kdd.zip"
    if not archive_path.exists():
        print("Downloading the UCI Census-Income archive ...")
        request = Request(DATASET_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(request) as response:
            archive_path.write_bytes(response.read())
    with zipfile.ZipFile(archive_path) as archive:
        tar_bytes = archive.read("census.tar.gz")
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as archive:
        for filename in RAW_FILES:
            destination = raw_dir / filename
            if not destination.exists():
                print(f"Extracting {filename} ...")
                destination.write_bytes(archive.extractfile(filename).read())


def load_local_df(root=Path(".")):
    """Return the processed adult DataFrame, downloading and preparing it if absent."""
    root = Path(root)
    path = root / "data" / "processed" / "census_income_adults.csv"
    if not path.exists():
        download_raw_files(root)
        frames = [
            pd.read_csv(
                root / "data" / "raw" / name, header=None, names=COLUMNS, skipinitialspace=True
            )
            for name in RAW_FILES
        ]
        combined = pd.concat(frames, ignore_index=True)
        print(f"Combined rows: {len(combined):,}")
        assert len(combined) == 299_285
        adults = combined.loc[combined["age"] >= 18].drop(columns="instance_weight").copy()
        print(f"Rows after age >= 18: {len(adults):,}")
        assert len(adults) == 215_574
        path.parent.mkdir(parents=True, exist_ok=True)
        adults.to_csv(path, index=False)
    return pd.read_csv(path, skipinitialspace=True)


def load_classification_data(root=Path(".")):
    """Return the fixed 80/20 split, 30,000-row CV sample, and stratified folds."""
    df = load_local_df(root)
    X, y = prepare_xy(df)
    X = select_features(X, include_migration=False)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_dev, _, y_dev, _ = train_test_split(
        X_train, y_train, train_size=30_000, stratify=y_train, random_state=42
    )
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_dev, y_dev))
    assert X.shape[1] == 33 and len(X_train) == 172_459 and len(X_test) == 43_115
    assert len(X_dev) == 30_000 and len(folds) == 5
    return ClassificationData(X_train, y_train, X_dev, y_dev, folds, X, y, X_test, y_test)


def load_training_data(repo_root=Path(".")):
    """Return only training data and development folds; do not expose test rows."""
    data = load_classification_data(repo_root)
    return TrainingData(data.X_train, data.y_train, data.X_dev, data.y_dev, data.folds)


def clustering_sample(X_dev, y_dev):
    """Return 10,000 stratified training rows and labels for post-fit profiles."""
    X_sample, _, y_sample, _ = train_test_split(
        X_dev, y_dev, train_size=10_000, stratify=y_dev, random_state=42
    )
    assert len(X_sample) == 10_000 and X_sample.index.equals(y_sample.index)
    assert np.isclose(y_sample.mean(), y_dev.mean(), atol=1 / len(y_sample), rtol=0)
    return X_sample, y_sample
