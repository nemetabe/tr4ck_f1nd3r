"""KMeans + DBSCAN clustering — the algorithm choice already validated
in your 04_clustering.ipynb (elbow + silhouette selection, plus DBSCAN
for outlier detection).

Worth flagging explicitly: earlier architecture discussion suggested
UMAP+HDBSCAN instead (arbitrary cluster shapes, no forced k, points
allowed to stay unclustered). That was a suggestion made without
seeing this notebook — you already have a working, validated
KMeans/DBSCAN pipeline with real evaluation numbers (silhouette, ARI
against playlists). Swapping to HDBSCAN is a live decision to
revisit deliberately, not something this port should silently do for
you. Ported as-is from 04_clustering.ipynb, sections 2-4.
"""
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors


def select_k_by_silhouette(
    X: np.ndarray, k_range: range, random_state: int = 42
) -> tuple[int, list[float], list[float]]:
    inertias, sil_scores = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X, labels,
                                           sample_size=min(len(X), 2000)))
    best_k = list(k_range)[int(np.argmax(sil_scores))]
    return best_k, inertias, sil_scores


def fit_kmeans(X: np.ndarray, k: int, random_state: int = 42) -> KMeans:
    km = KMeans(n_clusters=k, random_state=random_state, n_init=20)
    km.fit(X)
    return km


def estimate_dbscan_eps(X: np.ndarray,
                        n_neighbors: int = 5,
                        percentile: float = 90.0) -> float:
    """Uses the k-distance graph elbow (approximated here via
    percentile) to pick a starting eps — see the notebook's plotted
    k-distance graph if you want to eyeball this instead of trusting
    the percentile heuristic."""
    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(X)
    distances, _ = nbrs.kneighbors(X)
    k_distances = np.sort(distances[:, n_neighbors - 1])[::-1]
    return float(np.percentile(k_distances, percentile))


def fit_dbscan(X: np.ndarray, eps: float, min_samples: int = 5) -> DBSCAN:
    db = DBSCAN(eps=eps, min_samples=min_samples)
    db.fit(X)
    return db
