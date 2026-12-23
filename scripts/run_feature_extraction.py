"""CLI entrypoint: extracts audio features for every track in
rekordbox_tracks.csv, with caching. Ported/restructured from
02_audio_feature_extraction.ipynb's batch-extraction loop (section 7).

This is the only file in the package allowed to touch argv/stdout —
pipeline logic itself (ingest/, convert/, features/) stays import-only,
so wrapping it in a FastAPI service later costs nothing.
"""

from pathlib import Path

from pandas import pandas as pd
from tqdm import tqdm

from tr4ck_f1nd3r.convert.caching import cache_key
from tr4ck_f1nd3r.convert.caching import save as cache_save, load as cache_load
from tr4ck_f1nd3r.convert.decoder import load_waveform
from tr4ck_f1nd3r.features.aggregator import extract_features
from tr4ck_f1nd3r.storage.repository import ArtifactRepository

OFFSET, DURATION, SR = 30.0, 120.0, 44100
PARAMS = {"offset": OFFSET, "duration": DURATION, "sr": SR}


def main():
    repo = ArtifactRepository(Path("data/processed"), Path("data/cache"))
    df_tracks = repo.load_csv("rekordbox_tracks.csv")

    df_tracks["file_exists"] = df_tracks["file_path"].apply(
        lambda p: Path(p).exists() if pd.notna(p) else False
    )
    df_extract = df_tracks[df_tracks["file_exists"]].reset_index(drop=True)

    results, failures, cache_hits = {}, [], 0
    for _, row in tqdm(df_extract.iterrows(), total=len(df_extract), desc="Extracting"):
        fp = row["file_path"]
        key = cache_key(fp, PARAMS)

        # 1. Check Cache
        cached = cache_load(repo.cache_dir, key)
        if cached is not None:
            results[row["id"]] = cached
            cache_hits += 1
            continue

        # 2. Log active file (tqdm.write keeps the progress bar at the bottom!)
        tqdm.write(f" -> Processing: {Path(fp).name}")

        # 3. Load Waveform
        loaded = load_waveform(fp, OFFSET, DURATION, SR)
        if loaded is None:
            tqdm.write(f" [!] FAILED: Skipping unreadable/corrupt file: {Path(fp).name}")
            failures.append({"id": row["id"], "file_path": fp})
            continue

        # 4. Extract Features
        y, sr = loaded
        feats = extract_features(
            y, sr, fp, OFFSET, DURATION, rekordbox_bpm=row.get("bpm")
            )
        cache_save(repo.cache_dir, key, feats)
        results[row["id"]] = feats

    df_audio = pd.DataFrame.from_dict(results, orient="index")
    df_audio.index.name = "id"
    df_audio = df_audio.reset_index()

    repo.save_pickle(df_audio, "audio_features.pkl")
    if failures:
        repo.save_csv(pd.DataFrame(failures), "extraction_failures.csv")

    print(f"Extracted: {len(results):,}")
    print(f"Failed: {len(failures):,}")
    print(f"Cache hits: {cache_hits:,}")


if __name__ == "__main__":
    main()
