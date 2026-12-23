"""CLI entrypoint: fits KMeans + DBSCAN, validates against playlist
co-occurrence and play-count behavior, saves cluster assignments.
Ported from 04_clustering.ipynb. Requires run_feature_engineering.py
to have run first.
"""
import pickle
from pathlib import Path

from tr4ck_f1nd3r.discovery.cluster_engine import (
    estimate_dbscan_eps, fit_dbscan, fit_kmeans, select_k_by_silhouette,
)
from tr4ck_f1nd3r.discovery.validation import (
    cluster_profiles, playlist_agreement, top_played_cluster_purity,
)
from tr4ck_f1nd3r.storage.repository import ArtifactRepository

K_RANGE = range(3, 16)


def main():
    repo = ArtifactRepository(Path("data/processed"), Path("data/cache"))

    df = repo.load_pickle("combined_dataset.pkl")
    X_scaled = repo.load_pickle("features_scaled.pkl").values
    feature_cols = repo.load_pickle("feature_cols.pkl")
    playlists = repo.load_csv("playlist_membership.csv")

    best_k, inertias, sil_scores = select_k_by_silhouette(X_scaled, K_RANGE)
    print(f"Best k by silhouette: {best_k} (score={max(sil_scores):.3f})")

    km = fit_kmeans(X_scaled, best_k)
    df["cluster"] = km.labels_

    eps = estimate_dbscan_eps(X_scaled)
    db = fit_dbscan(X_scaled, eps)
    
    df["dbscan_cluster"] = db.labels_
    df["is_outlier"] = (db.labels_ == -1).astype(int)
    
    df_outlier_sum = df['is_outlier'].sum()
    df_outlier_mean = df['is_outlier'].mean()*100
    print(f"DBSCAN outliers: {df_outlier_sum:,} ({df_outlier_mean:.1f}%)")

    ari = playlist_agreement(df, playlists)
    purity = top_played_cluster_purity(df)
    
    ari_str = f"{ari:.3f}" if ari is not None else "not enough s-playlist data"
    print(f"Playlist agreement (ARI): {ari_str}")
    print(f"Top-10%-played cluster purity: {purity:.3f}")
    print(f"(chance baseline: {1/best_k:.3f})")

    print("\nCluster profiles:")
    print(cluster_profiles(df, feature_cols).T.to_string())

    repo.save_csv(df, "tracks_with_clusters.csv")
    with open(repo.processed_dir / "kmeans_model.pkl", "wb") as f:
        pickle.dump(km, f)

    print("\nSaved tracks_with_clusters.csv, kmeans_model.pkl")


if __name__ == "__main__":
    main()