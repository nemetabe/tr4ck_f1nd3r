"""Sanity-checks whether clustering recovered anything meaningful:
does play history and playlist co-occurrence agree with the clusters
found? Ported from 04_clustering.ipynb, sections 6-8.

The manual listening test (section 7 in the notebook — "listen to 5
random tracks per cluster, can you articulate what they share?")
deliberately isn't automated here. That's the actual acceptance
criterion for whether Phase 1 worked at all — keep doing it as a
human step, don't let this module's numbers substitute for it.
"""
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import LabelEncoder


def playlist_agreement(df: pd.DataFrame, playlists: pd.DataFrame, cluster_col: str = "cluster") -> float | None:
    """Adjusted Rand Index between cluster assignment and single-playlist
    membership. Only tracks in exactly one playlist are used — cleaner
    ground truth than multi-playlist tracks. None if there isn't enough
    single-playlist data to evaluate."""
    pl_counts = playlists.groupby("track_id")["playlist_name"].nunique()
    single_pl_ids = pl_counts[pl_counts == 1].index

    df_single = df[df["id"].isin(single_pl_ids)].merge(
        playlists[playlists["track_id"].isin(single_pl_ids)][["track_id", "playlist_name"]],
        left_on="id", right_on="track_id", how="inner",
    )
    if len(df_single) == 0:
        return None

    le = LabelEncoder()
    playlist_labels = le.fit_transform(df_single["playlist_name"])
    return float(adjusted_rand_score(playlist_labels, df_single[cluster_col].values))


def top_played_cluster_purity(df: pd.DataFrame, cluster_col: str = "cluster", top_frac: float = 0.10) -> float:
    """What fraction of your most-played tracks land in a single
    dominant cluster? Compare against the chance baseline (1/k)."""
    top_played = df.nlargest(int(len(df) * top_frac), "play_count")
    return float(top_played[cluster_col].value_counts().iloc[0] / len(top_played))


def cluster_profiles(df: pd.DataFrame, feature_cols: list[str], cluster_col: str = "cluster") -> pd.DataFrame:
    """Per-cluster feature means — the manual-inspection half of
    'what does each cluster actually sound like'. A random-forest
    feature-importance explainer (discussed earlier in chat) is a
    more rigorous upgrade to this, not yet in your notebooks — a real
    Phase 1.5 addition, not a straight port."""
    return df.groupby(cluster_col)[feature_cols].mean().round(3)
