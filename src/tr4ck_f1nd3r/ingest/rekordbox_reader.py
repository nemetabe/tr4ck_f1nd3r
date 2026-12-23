"""Reads raw track and playlist data from the Rekordbox database.

Schema note: this module standardizes on lowercase snake_case column
names throughout (id, title, artist, bpm, file_path, ...). Your two
original ingestion notebooks (00_rekordbox_setup vs 01_explore_rekordbox)
disagreed on casing — one produced ID/BPM/FolderPath, the other
id/bpm/file_path — and downstream notebooks (02, 03) were written
assuming the lowercase version. This module is the single source of
truth going forward, matching what 02/03 already expect.
"""
from pyrekordbox.db6 import Rekordbox6Database
import pandas as pd


def _safe_getattr_chain(obj, *attrs):
    """Chain attribute access safely — 
                        returns None at the first missing link."""
    for attr in attrs:
        if obj is None:
            return None
        obj = getattr(obj, attr, None)
    return obj


def load_tracks(db: Rekordbox6Database) -> pd.DataFrame:
    """Flatten Rekordbox DjmdContent ORM objects into a DataFrame.

    Only tracks with a resolvable file_path are kept — unlinked tracks
    can't be used for audio feature extraction downstream.
    """
    rows = []
    for t in db.get_content():
        rows.append({
            "id": t.ID,
            "title": t.Title,
            "artist": _safe_getattr_chain(t, "Artist", "Name"),
            "album": _safe_getattr_chain(t, "Album", "Name"),
            "genre": _safe_getattr_chain(t, "Genre", "Name"),
            "label": _safe_getattr_chain(t, "Label", "Name"),
            "bpm": t.BPM,
            "key": t.KeyName,
            "rating": t.Rating,
            "play_count": t.DJPlayCount,
            "date_created": t.DateCreated,
            "duration_sec": t.Length,
            "bit_rate": t.BitRate,
            "bit_depth": t.BitDepth,
            "file_path": t.FolderPath,
            "file_size": t.FileSize,
        })

    df = pd.DataFrame(rows)
    for col in ["bpm", "duration_sec", "bit_rate", "file_size"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date_created"] = pd.to_datetime(df["date_created"], errors="coerce")
    df["id"] = df["id"].astype(int)

    df = df[df["file_path"].notna()].reset_index(drop=True)
    return df


def load_playlists(db: Rekordbox6Database) -> pd.DataFrame:
    """Flatten playlist membership into one row per (track_id, playlist)."""
    rows = []
    for pl in db.get_playlist():
        for song in (pl.Songs or []):
            rows.append({
                "track_id": song.Content.ID if song.Content else None,
                "playlist_name": pl.Name,
                "playlist_id": pl.ID,
            })
    df = pd.DataFrame(rows).dropna(subset=["track_id"])
    df["track_id"] = df["track_id"].astype(int)
    return df
