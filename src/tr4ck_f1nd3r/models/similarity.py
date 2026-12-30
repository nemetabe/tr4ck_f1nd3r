"""Cosine similarity search over the scaled audio feature matrix.
Ported from 06_similarity_search.ipynb.

Two deliberate differences from the notebook:
- BPM is stored in hundredths (13450 = 134.50), so the tolerance is
  converted; the notebook's +/-5 would have meant +/-0.05 BPM.
- No cluster filter or preference weighting: the score is purely how
  close two tracks sound, so a listening test judges only the features.
"""
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

BPM_UNIT = 100  # Rekordbox stores BPM in hundredths


class SimilarityModel:
    def __init__(self, tracks: pd.DataFrame, features: pd.DataFrame):
        """Both frames come from run_feature_engineering.py and must share
        an index, otherwise scores would be attached to the wrong tracks."""
        if not tracks.index.equals(features.index):
            raise ValueError("tracks and features are not aligned; "
                             "re-run run_feature_engineering.py")
        if not tracks["id"].is_unique:
            raise ValueError("track ids must be unique")
        self.tracks = tracks.reset_index(drop=True)
        self.X = features.to_numpy()

    def search(self, text: str) -> pd.DataFrame:
        """Tracks whose artist + title contain every word of `text`."""
        names = (self.tracks["artist"].fillna("") + " "
                 + self.tracks["title"].fillna("")).str.casefold()
        mask = pd.Series(True, index=self.tracks.index)
        for word in text.casefold().split():
            mask &= names.str.contains(word, regex=False)
        return self.tracks[mask]

    def find_similar(self, track_id: int, n: int = 10,
                     bpm_tolerance: float | None = 5.0) -> pd.DataFrame:
        """The n closest tracks, best first, with a `similarity` column.

        bpm_tolerance is in real BPM; None searches every tempo.
        Raises KeyError if the track has no features.
        """
        rows = self.tracks.index[self.tracks["id"] == track_id]
        if rows.empty:
            raise KeyError(track_id)
        query = rows[0]

        mask = self.tracks.index != query
        if bpm_tolerance is not None:
            distance = (self.tracks["bpm"] - self.tracks.at[query, "bpm"]).abs()
            mask &= (distance <= bpm_tolerance * BPM_UNIT).to_numpy()

        result = self.tracks[mask].copy()
        if result.empty:
            return result.assign(similarity=pd.Series(dtype=float))
        result["similarity"] = cosine_similarity(self.X[[query]], self.X[mask])[0]
        return result.nlargest(n, "similarity")
