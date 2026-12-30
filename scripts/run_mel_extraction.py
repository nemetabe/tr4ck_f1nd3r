"""Cache log-mels for tracks listed in data/processed/rekordbox_tracks.csv."""
import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from tr4ck_f1nd3r.convert.decoder import load_waveform
from tr4ck_f1nd3r.features.mel import MEL, mel_path, save_mel

MAX_SECONDS = 3600.0  # longer than any track, so the whole file is read


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv",
                    type=Path,
                    default=Path("data/processed/rekordbox_tracks.csv"))
    ap.add_argument("--root", type=Path, default=Path("data/mel"))
    ap.add_argument("--min-plays", type=int, default=0)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = df[df["play_count"].fillna(0) >= args.min_plays]
    df = df[df["file_path"]
            .map(lambda p: isinstance(p, str) and Path(p).is_file())]
    if args.limit:
        df = df.head(args.limit)

    done, cached, failed = 0, 0, []
    for row in tqdm(df.itertuples(), total=len(df)):
        out = mel_path(args.root, row.id, Path(row.file_path).stat().st_size)
        if out.exists():
            cached += 1
            continue
        try:
            loaded = load_waveform(row.file_path, 0.0, MAX_SECONDS, MEL["sr"])
            if loaded is None:
                raise ValueError("unreadable or shorter than 1 s")
            save_mel(out, loaded[0])
            done += 1
        except Exception as e:  # one bad file must not stop the batch
            failed.append({"id": row.id, "error": str(e)})

    print(f"new {done}, cached {cached}, failed {len(failed)}")
    if failed:
        pd.DataFrame(failed).to_csv(args.root / "failures.csv", index=False)


if __name__ == "__main__":
    main()