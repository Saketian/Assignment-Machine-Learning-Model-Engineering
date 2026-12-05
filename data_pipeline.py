"""Ingestion, cleaning and leak-free split logic."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (CATEGORICAL_FEATURES, DATA_PATH, DATASET_URL, FEATURES,
                        NUMERIC_FEATURES, SEED, TARGET)


def load_data() -> pd.DataFrame:
    """Read the local CSV; fall back to the public mirror if it is missing."""
    source = DATA_PATH if DATA_PATH.exists() else DATASET_URL
    return pd.read_csv(source)


def build_preprocessor() -> ColumnTransformer:
    """Unfitted preprocessing graph. Fit it on training rows only."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES),
                              ("cat", categorical, CATEGORICAL_FEATURES)])


def stratified_split(df: pd.DataFrame):
    """60 / 20 / 20 stratified train / validation / test split."""
    X, y = df[FEATURES], df[TARGET]
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, random_state=SEED, stratify=y_tmp)
    return X_train, X_val, X_test, y_train, y_val, y_test


def temporal_split(df: pd.DataFrame, train_frac: float = 0.80):
    """Ordered out-of-time split.

    The dataset has no timestamp, so Tenure then Age is used as a chronological
    proxy (documented limitation). The first 80% is train, the last 20% is the
    out-of-time test block.
    """
    ordered = df.sort_values(by=["Tenure", "Age"], kind="stable")
    cut = int(len(ordered) * train_frac)
    train, test = ordered.iloc[:cut], ordered.iloc[cut:]
    return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET]
