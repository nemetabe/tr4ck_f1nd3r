"""Merges behavioral + audio features into one matrix and defines
which columns are actual ML features vs identifiers/metadata.
Ported from 03_feature_engineering.ipynb, sections 2 and 5-6.
"""
import pandas as pd

# Deliberately excluded: identifiers, free-text metadata, and anything
# already folded into a derived feature
#           (e.g. days_in_library -> plays_per_day).
# Title/artist/label in particular should never enter the model — see
# the fusion architecture note: they let a model shortcut on identity
# instead of learning from audio content.
EXCLUDE_COLS = [
    "id", "title", "artist", "album", "genre", "label", "key",
    "date_created", "file_path", "file_size", "bit_rate", "bit_depth",
    "days_in_library", "file_exists",
]


def fold_tempo(s: pd.Series, unit: int = 1) -> pd.Series:
    """Map tempo into the 90-180 BPM octave; 0 counts as missing."""
    low, high = 90 * unit, 180 * unit
    s = s.where(s > 0).astype(float)
    s = s.where(~(s < low), s * 2)
    return s.where(~(s >= high), s / 2)


def merge_sources(metadata: pd.DataFrame,
                  audio_features: pd.DataFrame) -> pd.DataFrame:
    df = metadata.merge(audio_features, on="id", how="inner")
    assert df["id"].nunique() == len(df), "Duplicate track IDs after merge - !"
    df["bpm"] = fold_tempo(df["bpm"], unit=100)  # Rekordbox: hundredths
    df["librosa_bpm"] = fold_tempo(df["librosa_bpm"])
    return df


AUDIO_PREFIXES = ("mfcc_", "spectral_", "rms_", "zcr_", "chroma_", "onset_")
AUDIO_COLS = {"bpm", "librosa_bpm", "mid_frequency_weight",
              "sub_bass_ratio", "hf_texture", "rhythmic_regularity"}


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns
            if c.startswith(AUDIO_PREFIXES) or c in AUDIO_COLS]


def fill_missing(df: pd.DataFrame,
                 feature_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Median-fills remaining NaNs (e.g. bpm_ratio when the tracker
    failed for one track) — not structural missingness, safe to fill.

    Columns that are entirely NaN (e.g. madmom_bpm if madmom isn't
    installed/wired up) get dropped instead — median of an all-NaN
    column is itself NaN, so fillna(median) silently does nothing and
    the NaN survives all the way into KMeans, which is what just
    happened. Returns the updated feature_cols so callers don't
    reference a column that no longer exists.
    """
    df = df.copy()
    all_nan_cols = [c for c in feature_cols if df[c].isnull().all()]
    if all_nan_cols:
        print("Dropping all-NaN feature columns ")
        print(f"(nothing to fill with): {all_nan_cols}")
        df = df.drop(columns=all_nan_cols)
        feature_cols = [c for c in feature_cols if c not in all_nan_cols]

    for col in feature_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    return df, feature_cols
