"""CLI entrypoint: exports Rekordbox library to rekordbox_tracks.csv +
playlist_membership.csv. Uses ingest/rekordbox_reader.py +
behavioral/engagement_features.py. Run before run_feature_extraction.py
if you ever need to regenerate from a fresh Rekordbox export.
"""

from pathlib import Path

from pyrekordbox.db6 import Rekordbox6Database

from tr4ck_f1nd3r.behavioral.engagement_features import (
    add_engagement_features,
    add_playlist_counts,
)
from tr4ck_f1nd3r.ingest.rekordbox_reader import load_playlists, load_tracks
from tr4ck_f1nd3r.storage.repository import ArtifactRepository


def main():
    repo = ArtifactRepository(Path("data/processed"), Path("data/cache"))

    db = Rekordbox6Database()
    tracks = load_tracks(db)
    playlists = load_playlists(db)
    db.close()

    tracks = add_playlist_counts(tracks, playlists)
    tracks = add_engagement_features(tracks)

    repo.save_csv(tracks, "rekordbox_tracks.csv")
    repo.save_csv(playlists, "playlist_membership.csv")

    never_played = (tracks["play_count"] == 0).sum()
    playlist_pr = playlists["playlist_id"].nunique()
    print(f"Tracks:  {len(tracks):,} -> data/processed/rekordbox_tracks.csv")
    print(f"Playlists:{playlist_pr:,} -> data/processed/playlist_membership.csv")
    played_perc = never_played / len(tracks) * 100
    print(f"Never played: {never_played:,} ({played_perc:.1f}%)")


if __name__ == "__main__":
    main()
