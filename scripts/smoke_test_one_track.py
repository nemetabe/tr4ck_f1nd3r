"""Runs one track through convert -> features end-to-end and prints
a diagnostic report. Run this before pointing run_feature_extraction.py
at your full library — it's much faster to debug one file than to
find out something's broken 2,000 tracks in.

Usage: python scripts/smoke_test_one_track.py /path/to/track.mp3 [rekordbox_bpm]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tr4ck_f1nd3r.convert.decoder import load_waveform, get_safe_window
from tr4ck_f1nd3r.features.aggregator import extract_features
from tr4ck_f1nd3r.features.rhythm import MADMOM_AVAILABLE

OFFSET, DURATION, SR = 30.0, 120.0, 44100


def main():
    if len(sys.argv) < 2:
        print("Usage: python smoke_test_one_track.py <filepath> [rekordbox_bpm]")
        sys.exit(1)

    filepath = sys.argv[1]
    rekordbox_bpm = float(sys.argv[2]) if len(sys.argv) > 2 else None

    print(f"File:            {filepath}")
    print(f"madmom present:  {MADMOM_AVAILABLE}")

    safe_offset, safe_duration = get_safe_window(filepath, OFFSET, DURATION)
    print(f"Analysis window: offset={safe_offset:.1f}s duration={safe_duration:.1f}s "
          f"(requested {OFFSET}/{DURATION})")

    loaded = load_waveform(filepath, OFFSET, DURATION, SR)
    if loaded is None:
        print("FAILED: could not load waveform (file unreadable or under 1s of audio)", loaded)
        sys.exit(1)

    y, sr = loaded
    print(f"Waveform:        {len(y):,} samples at {sr}Hz ({len(y)/sr:.1f}s)")

    feats = extract_features(y, sr, filepath, OFFSET, DURATION, rekordbox_bpm=rekordbox_bpm)

    print(f"\nFeatures extracted: {len(feats)}")
    nan_feats = [k for k, v in feats.items() if v != v]  # NaN != NaN
    print(f"NaN features:       {len(nan_feats)} {nan_feats if nan_feats else ''}")

    print("\n--- key values ---")
    for k in ["librosa_bpm", "madmom_bpm", "bpm_ratio_librosa_rb",
              "rhythmic_regularity", "mid_frequency_weight",
              "sub_bass_ratio", "hf_texture", "spectral_flux"]:
        print(f"  {k:<28} {feats.get(k)}")

    expected_min = 50  # ~55 in your original notebook; allow slack for madmom-absent NaN cases
    status = "OK" if len(feats) >= expected_min else "SHORT — check which extractor group failed"
    print(f"\nResult: {status} ({len(feats)} features, expected ~55)")


if __name__ == "__main__":
    main()
