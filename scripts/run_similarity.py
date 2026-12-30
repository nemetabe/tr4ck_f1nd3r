"""List the tracks that sound closest to one of yours.

    python scripts/run_similarity.py "drexciya soul"
    python scripts/run_similarity.py --id 123456 --any-tempo

Requires run_feature_engineering.py to have run first.
"""
import argparse
from pathlib import Path

import pandas as pd

from tr4ck_f1nd3r.models.similarity import BPM_UNIT, SimilarityModel
from tr4ck_f1nd3r.storage.repository import ArtifactRepository

MAX_MATCHES = 20


def show(df: pd.DataFrame, extra: tuple[str, ...] = ()) -> str:
    out = df[["id", "artist", "title", "bpm", *extra]].copy()
    out["artist"] = out["artist"].fillna("-").str.slice(0, 30)
    out["title"] = out["title"].fillna("-").str.slice(0, 50)
    out["bpm"] = (out["bpm"] / BPM_UNIT).round(1)
    return out.round(3).to_string(index=False)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    query = ap.add_mutually_exclusive_group(required=True)
    query.add_argument("text", nargs="?", help="words from the artist or title")
    query.add_argument("--id", type=int, help="Rekordbox track id")
    ap.add_argument("-n", type=int, default=10)
    tempo = ap.add_mutually_exclusive_group()
    tempo.add_argument("--bpm-tolerance", type=float, default=5.0)
    tempo.add_argument("--any-tempo", action="store_true")
    args = ap.parse_args()

    repo = ArtifactRepository(Path("data/processed"), Path("data/cache"))
    model = SimilarityModel(repo.load_pickle("combined_dataset.pkl"),
                            repo.load_pickle("features_scaled.pkl"))

    if args.id is not None:
        found = model.tracks[model.tracks["id"] == args.id]
    else:
        found = model.search(args.text)
    if found.empty:
        ap.exit(1, "No match among the tracks that have features.\n")
    if len(found) > 1:
        print(f"{len(found)} matches; pick one with --id:\n")
        print(show(found.head(MAX_MATCHES)))
        return

    print("Query:\n" + show(found) + "\n")
    result = model.find_similar(
        int(found["id"].iloc[0]), n=args.n,
        bpm_tolerance=None if args.any_tempo else args.bpm_tolerance)
    if result.empty:
        print("Nothing within that tempo range; try --any-tempo.")
    else:
        print(show(result, extra=("similarity",)))


if __name__ == "__main__":
    main()
