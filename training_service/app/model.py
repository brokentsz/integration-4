"""Data loading and model pipelines (baseline Ridge and XGBoost)."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "ames_train.csv"

SEED = 42
TEST_SIZE = 0.2

# Feature names = the API-to-model contract (unchanged since Practice 1).
NUMERIC = ["GrLivArea", "TotalBsmtSF", "GarageArea", "YearBuilt", "OverallQual"]
CATEGORICAL = ["MSZoning"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "SalePrice"

CSV_COLUMNS = {
    "Gr Liv Area": "GrLivArea",
    "Total Bsmt SF": "TotalBsmtSF",
    "Garage Area": "GarageArea",
    "Year Built": "YearBuilt",
    "Overall Qual": "OverallQual",
    "MS Zoning": "MSZoning",
}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    df = df.rename(columns=CSV_COLUMNS)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Training dataset is missing columns: {sorted(missing)}")
    df = df[FEATURES + [TARGET]].dropna(subset=[TARGET]).reset_index(drop=True)
    # Numeric features as float64: the logged signature then declares
    # "double", and integer values coming from the API are accepted.
    df[NUMERIC] = df[NUMERIC].astype("float64")
    df[CATEGORICAL] = df[CATEGORICAL].astype("string").astype(object)
    return df


def build_baseline() -> Pipeline:
    """The Ridge model of Practices 1-3 (scaled numerics, one-hot zoning)."""
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUMERIC),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])
    return Pipeline([("preprocess", prep), ("regressor", Ridge(alpha=1.0))])


def build_model(params: dict) -> Pipeline:
    """Normative XGBoost pipeline (R2.2/R2.3): median imputation as a
    safeguard, one-hot zoning, no scaling, log1p target transformation
    INSIDE the artifact (TransformedTargetRegressor)."""
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([
        ("prep", prep),
        ("model", TransformedTargetRegressor(
            regressor=XGBRegressor(**params, random_state=SEED, n_jobs=4),
            func=np.log1p,        # training in the log scale
            inverse_func=np.expm1,  # predictions returned in dollars
        )),
    ])


def evaluate(model, X, y) -> dict[str, float]:
    """Hold-out metrics, identical for the baseline and XGBoost (R2.1)."""
    pred = model.predict(X)
    return {
        "test_r2": float(r2_score(y, pred)),
        "test_mae": float(mean_absolute_error(y, pred)),
        "test_rmse": float(root_mean_squared_error(y, pred)),
        "test_mape": float(mean_absolute_percentage_error(y, pred)),
    }
