"""Reads raw track, playlist and play-history data from the Rekordbox database.

Schema note: this module standardizes on lowercase snake_case column
names throughout (id, title, artist, bpm, file_path, ...). Your two
original ingestion notebooks (00_rekordbox_setup vs 01_explore_rekordbox)
disagreed on casing — one produced ID/BPM/FolderPath, the other
id/bpm/file_path — and downstream notebooks (02, 03) were written
assuming the lowercase version. This module is the single source of
truth going forward, matching what 02/03 already expect.
"""
from pathlib import Path

import pandas as pd
from pyrekordbox import MasterDatabase


def _safe_getattr_chain(obj, *attrs):
    """Chain attribute access safely — 
                        returns None at the first missing link."""
    for attr in attrs:
        if obj is None:
            return None
        obj = getattr(obj, attr, None)
    return obj


def _live(rows):
    """Skip rows Rekordbox has marked deleted but not purged yet."""
    return (r for r in rows if not r.rb_local_deleted)


def load_tracks(db: MasterDatabase) -> pd.DataFrame:
    """Flatten Rekordbox DjmdContent ORM objects into a DataFrame.

    Only tracks with a resolvable file_path are kept — unlinked tracks
    can't be used for audio feature extraction downstream. A path may
    still point at a missing file: check file_exists.
    """
    rows = []
    for t in _live(db.get_content()):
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
            "analysis_path": t.AnalysisDataPath,
        })

    df = pd.DataFrame(rows)
    for col in ["bpm", "duration_sec", "bit_rate", "file_size"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date_created"] = pd.to_datetime(df["date_created"], errors="coerce")
    df["id"] = df["id"].astype(int)

    df = df[df["file_path"].notna()].reset_index(drop=True)
    df["file_exists"] = df["file_path"].map(lambda p: Path(p).is_file())
    return df


def load_playlists(db: MasterDatabase) -> pd.DataFrame:
    """Flatten playlist membership into one row per (track_id, playlist)."""
    rows = []
    for pl in _live(db.get_playlist()):
        for song in _live(pl.Songs or []):
            rows.append({
                "track_id": song.Content.ID if song.Content else None,
                "playlist_name": pl.Name,
                "playlist_id": pl.ID,
            })
    df = pd.DataFrame(rows).dropna(subset=["track_id"])
    df["track_id"] = df["track_id"].astype(int)
    return df


HISTORY_COLS = ["session_id", "session_name", "session_date",
                "position", "track_id", "played_at"]


def load_history(db: MasterDatabase) -> pd.DataFrame:
    """One row per play, in the order the tracks were played.

    played_at (UTC) is when Rekordbox logged the play.
    """
    rows = []
    for session in _live(db.get_history()):
        for song in _live(session.Songs or []):
            rows.append({
                "session_id": session.ID,
                "session_name": session.Name,
                "session_date": session.DateCreated,
                "position": song.TrackNo,
                "track_id": int(song.ContentID),
                "played_at": song.created_at,
            })
    df = pd.DataFrame(rows, columns=HISTORY_COLS)
    return df.sort_values(["session_date", "session_id", "position"],
                          ignore_index=True)
