"""Derives behavioral/engagement features from Rekordbox usage data.

These are distinct from audio-signal features (see features/) — they
come from how you've actually used the track (plays, ratings, playlist
membership), not from analyzing the waveform. Ported from
01_explore_rekordbox.ipynb + the cold-start section of
03_feature_engineering.ipynb.
"""
import numpy as np
import pandas as pd


def add_playlist_counts(tracks: pd.DataFrame,
                        playlists: pd.DataFrame) -> pd.DataFrame:
    counts = (
        playlists.groupby("track_id")["playlist_id"]
        .nunique()
        .reset_index()
        .rename(columns={"playlist_id": "playlist_count"})
    )
    df = tracks.merge(counts, left_on="id", right_on="track_id", how="left")
    df["playlist_count"] = df["playlist_count"].fillna(0).astype(int)
    return df.drop(columns=["track_id"])


def add_engagement_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds days_in_library, plays_per_day,
            is_played, is_rated, preference_score.

    preference_score = log(play_count)*0.5  + 
                            (rating/5)*0.4  +   (playlist_count/max)*0.1

    Log dampens extreme play counts; rating is direct signal; playlist
    count is a proxy for curation centrality. These weights are
    reasonable defaults, not empirically tuned — revisit if the
    distribution looks off (see 03_feature_engineering's PCA/domain
    feature inspection section for how to sanity-check that).
    """
    df = df.copy()
    today = pd.Timestamp.now()
    df["days_in_library"] = (today - df["date_created"]).dt.days
    df["plays_per_day"] = df["play_count"] / df["days_in_library"].clip(
                                                                        lower=1
                                                                        )
    df["is_played"] = (df["play_count"] > 0).astype(int)
    df["is_rated"] = (df["rating"] > 0).astype(int)

    max_playlist = df["playlist_count"].max() or 1
    df["preference_score"] = (
        np.log1p(df["play_count"]) * 0.5
        + (df["rating"].fillna(0) / 5.0) * 0.4
        + (df["playlist_count"] / max_playlist) * 0.1
    )
    return df


def split_cold_warm(df: pd.DataFrame,
                    strategy: str = "candidates") -> tuple[pd.DataFrame,
                                                           pd.DataFrame]:
    """Splits tracks by play history.

    strategy:
      'candidates'  — train on played (warm) tracks, 
                        keep unplayed as separate candidates
      'exclude'     — drop unplayed tracks entirely
      'include_all' — keep everything (preference_score=0 for cold tracks)
    """
    cold = df[df["play_count"] == 0]
    warm = df[df["play_count"] > 0]

    if strategy == "candidates":
        return warm.copy(), cold.copy()
    elif strategy == "exclude":
        return warm.copy(), pd.DataFrame()
    elif strategy == "include_all":
        return df.copy(), pd.DataFrame()
    raise ValueError(f"Unknown cold-start strategy: {strategy}")
