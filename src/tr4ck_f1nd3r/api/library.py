"""Read-only view of the ingested library, for the preview API."""
import hashlib
from pathlib import Path

import pandas as pd

from tr4ck_f1nd3r.storage.repository import ArtifactRepository

BPM_UNIT = 100  # Rekordbox stores BPM in hundredths


def _plain(record: dict) -> dict:
    """NaN is not valid JSON; send null instead."""
    return {k: None if pd.isna(v) else v for k, v in record.items()}


def mix_key(mix_id: str) -> str:
    """Short, stable and URL-safe, unlike the cue sheet's path."""
    return hashlib.sha1(mix_id.encode()).hexdigest()[:10]


class Library:
    def __init__(self, repo: ArtifactRepository, analysis_root: Path):
        self.analysis_root = analysis_root
        self.tracks = repo.load_csv("rekordbox_tracks.csv").set_index("id")
        mixes = repo.load_csv("mixes.csv")
        mixes["track_id"] = mixes["track_id"].astype("Int64")
        self._mixes = {mix_key(m): (Path(m), rows)
                       for m, rows in mixes.groupby("mix_id")}

    def mixes(self) -> list[dict]:
        """Newest first; the file name holds the recording date."""
        items = [self._summary(key) for key in self._mixes]
        return sorted(items, key=lambda m: (m["title"], m["folder"]), reverse=True)

    def mix(self, key: str) -> dict:
        """Raises KeyError for an unknown mix."""
        _, rows = self._mixes[key]
        info = self.tracks[["bpm", "key", "duration_sec"]]
        rows = rows.sort_values("position").join(info, on="track_id")
        rows["bpm"] = rows["bpm"] / BPM_UNIT
        cols = ["position", "start_sec", "track_id", "artist", "title",
                "bpm", "key", "duration_sec"]
        return {**self._summary(key),
                "tracks": [_plain(r) for r in rows[cols].to_dict("records")]}

    def _summary(self, key: str) -> dict:
        path, rows = self._mixes[key]
        return {"key": key, "title": path.stem.removeprefix("01 "),
                "folder": path.parent.as_posix(), "track_count": len(rows)}

    def audio_file(self, track_id: int) -> Path:
        """Raises KeyError for an unknown track, FileNotFoundError if the
        file has moved."""
        path = Path(self.tracks.at[track_id, "file_path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def waveform_file(self, track_id: int) -> Path:
        """The .EXT file holding the colour waveform; raises like audio_file."""
        relative = self.tracks.at[track_id, "analysis_path"]
        if pd.isna(relative):
            raise FileNotFoundError(track_id)
        path = (self.analysis_root / relative.lstrip("/")).with_suffix(".EXT")
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
