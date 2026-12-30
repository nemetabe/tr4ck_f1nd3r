"""Export the Rekordbox library, playlists, play history and recorded mixes.

    python scripts/run_ingest.py
    python scripts/run_ingest.py --out /tmp/check   # leave data/processed alone

Writes rekordbox_tracks.csv, playlist_membership.csv, play_history.csv and
mixes.csv. The Rekordbox database is only read, never changed.
"""
import argparse
from pathlib import Path

from pyrekordbox import MasterDatabase

from tr4ck_f1nd3r.behavioral.engagement_features import (
    add_engagement_features,
    add_playlist_counts,
)
from tr4ck_f1nd3r.ingest.cue_reader import load_mixes
from tr4ck_f1nd3r.ingest.rekordbox_reader import (
    load_history,
    load_playlists,
    load_tracks,
)
from tr4ck_f1nd3r.storage.repository import ArtifactRepository


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--recordings", type=Path,
                    default=Path.home() / "Music/PioneerDJ/Recording")
    args = ap.parse_args()

    db = MasterDatabase()
    try:
        tracks = load_tracks(db)
        playlists = load_playlists(db)
        history = load_history(db)
    finally:
        db.close()
    mixes = load_mixes(args.recordings, tracks)

    tracks = add_playlist_counts(tracks, playlists)
    tracks = add_engagement_features(tracks)

    repo = ArtifactRepository(args.out, Path("data/cache"))
    repo.save_csv(tracks, "rekordbox_tracks.csv")
    repo.save_csv(playlists, "playlist_membership.csv")
    repo.save_csv(history, "play_history.csv")
    repo.save_csv(mixes, "mixes.csv")

    missing = ~tracks["file_exists"]
    never_played = tracks["play_count"] == 0
    print(f"Tracks:       {len(tracks):,} ({missing.sum():,} missing files)")
    print(f"Never played: {never_played.sum():,} ({never_played.mean():.1%})")
    print(f"Playlists:    {playlists['playlist_id'].nunique():,}")
    print(f"History:      {len(history):,} plays "
          f"in {history['session_id'].nunique():,} sessions")
    print(f"Mixes:        {mixes['mix_id'].nunique():,} "
          f"({mixes['track_id'].notna().sum():,} of {len(mixes):,} "
          "tracks matched)")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
