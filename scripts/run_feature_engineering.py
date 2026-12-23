"""CLI entrypoint: merges metadata + audio features, applies cold-start
split, drops redundant features, scales. Ported from
03_feature_engineering.ipynb. Requires rekordbox_tracks.csv (run_ingest.py)
and audio_features.pkl (run_feature_extraction.py) to already exist —
which in your case, audio_features.pkl already does.
"""
from pathlib import Path

from tr4ck_f1nd3r.behavioral.engagement_features import split_cold_warm
from tr4ck_f1nd3r.discovery.correlation_filter import drop_redundant
from tr4ck_f1nd3r.discovery.feature_matrix import (
    fill_missing, merge_sources, select_feature_columns,
)
from tr4ck_f1nd3r.discovery.scaler import fit_scaler, save_scaler
from tr4ck_f1nd3r.storage.repository import ArtifactRepository

COLD_START_STRATEGY = "candidates"  # 'candidates' | 'exclude' | 'include_all'
CORR_THRESHOLD = 0.90


def main():
    repo = ArtifactRepository(Path("data/processed"), Path("data/cache"))

    metadata = repo.load_csv("rekordbox_tracks.csv")
    audio_features = repo.load_pickle("audio_features.pkl")

    df = merge_sources(metadata, audio_features)
    df_train, df_candidates = split_cold_warm(df, strategy=COLD_START_STRATEGY)

    feature_cols = select_feature_columns(df_train)
    df_train, feature_cols = fill_missing(df_train, feature_cols)

    X_raw = df_train[feature_cols]
    X_raw = drop_redundant(X_raw, threshold=CORR_THRESHOLD)
    feature_cols = list(X_raw.columns)

    scaler, df_scaled = fit_scaler(X_raw)

    repo.save_pickle(df_train, "combined_dataset.pkl")
    repo.save_pickle(df_scaled, "features_scaled.pkl")
    repo.save_pickle(feature_cols, "feature_cols.pkl")
    save_scaler(scaler, repo.processed_dir / "scaler.pkl")
    if len(df_candidates):
        repo.save_pickle(df_candidates, "cold_candidates.pkl")

    print(f"Training tracks: {len(df_train):,}")
    print(f"Features after correlation filter: {len(feature_cols)}")
    print(f"Cold candidates: {len(df_candidates):,}")


if __name__ == "__main__":
    main()