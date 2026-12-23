"""Generic on-disk cache for expensive per-file computations (audio
feature extraction now, MuQ embeddings later). Not audio-specific —
just a filepath+params -> pickled-result cache. Ported as-is from
02_audio_feature_extraction.ipynb's cache helpers.
"""
import hashlib
import pickle
from pathlib import Path
from typing import Optional


def cache_key(filepath: str, params: dict) -> str:
    """Deterministic cache key from filepath + extraction params."""
    content = f"{filepath}_{sorted(params.items())}"
    return hashlib.md5(content.encode()).hexdigest()


def load(cache_dir: Path, key: str) -> Optional[dict]:
    cache_file = cache_dir / f"{key}.pkl"
    if cache_file.exists():
        with open(cache_file, "rb") as f:
            return pickle.load(f)
    return None


def save(cache_dir: Path, key: str, value: dict) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(cache_dir / f"{key}.pkl", "wb") as f:
        pickle.dump(value, f)
