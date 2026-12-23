"""Reads/writes the pipeline's persisted artifacts. Centralizes the
path logic that was previously scattered as PROCESSED_DIR / '...'
literals throughout every notebook.
"""
import pickle
from pathlib import Path

import pandas as pd


class ArtifactRepository:
    def __init__(self, processed_dir: Path, cache_dir: Path):
        self.processed_dir = processed_dir
        self.cache_dir = cache_dir
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def save_csv(self, df: pd.DataFrame, name: str) -> Path:
        path = self.processed_dir / name
        df.to_csv(path, index=False)
        return path

    def load_csv(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.processed_dir / name)

    def save_pickle(self, obj, name: str) -> Path:
        path = self.processed_dir / name
        with open(path, "wb") as f:
            pickle.dump(obj, f)
        return path

    def load_pickle(self, name: str):
        with open(self.processed_dir / name, "rb") as f:
            return pickle.load(f)
