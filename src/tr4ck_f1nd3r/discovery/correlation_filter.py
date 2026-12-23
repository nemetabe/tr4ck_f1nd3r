"""Drops redundant features above a correlation threshold — keeps
the alphabetically-first column of each highly-correlated pair.
Ported from 03_feature_engineering.ipynb, section 7."""
import numpy as np
import pandas as pd


def find_correlated_pairs(X: pd.DataFrame,
                          threshold: float = 0.90
                          ) -> list[tuple[str, str, float]]:
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    return [
        (col, row, upper.loc[row, col])
        for col in upper.columns
        for row in upper.index
        if upper.loc[row, col] > threshold
    ]


def drop_redundant(X: pd.DataFrame, threshold: float = 0.90) -> pd.DataFrame:
    pairs = find_correlated_pairs(X, threshold)
    to_drop = set()
    for c1, c2, _ in pairs:
        if c1 not in to_drop:
            to_drop.add(c2)
    return X.drop(columns=list(to_drop))
