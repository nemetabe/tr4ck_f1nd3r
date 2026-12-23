"""Fits and persists the StandardScaler used before clustering — fit
once on the full library, reused for any new track scored later.
Ported from 03_feature_engineering.ipynb, section 8."""
import pickle
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler


def fit_scaler(X: pd.DataFrame) -> tuple[StandardScaler, pd.DataFrame]:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return scaler, pd.DataFrame(X_scaled, columns=X.columns, index=X.index)


def save_scaler(scaler: StandardScaler, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(scaler, f)


def load_scaler(path: Path) -> StandardScaler:
    with open(path, "rb") as f:
        return pickle.load(f)
