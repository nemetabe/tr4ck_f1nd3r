"""Decodes and windows raw audio into a waveform ready for feature
extraction.

This is the piece that was previously fused *inside* extract_features()
in 02_audio_feature_extraction.ipynb — pulled out here so everything in
features/ can be a pure "given a waveform, compute a number" function
that never has to know about file paths, offsets, or short-track
handling. That separation is what makes features/ testable and reusable
for the MuQ embedding path later.
"""
from typing import Optional

import librosa
import numpy as np
import soundfile as sf


def get_safe_window(filepath: str,
                    desired_offset: float,
                    duration: float) -> tuple[float, float]:
    """Adjusts (offset, duration) for tracks shorter than the desired window.

    Falls back to the middle section if the track is too short for the
    desired offset+duration; uses whatever's available if it's shorter
    than even that.
    """
    try:
        total = sf.info(filepath).duration
    except Exception:
        # If soundfile can't read it, librosa.load will fail too — the
        # caller's exception handling takes over from there.
        return desired_offset, duration

    if total < desired_offset + duration:
        safe_offset = max(0.0, (total - duration) / 2)
        safe_duration = min(duration, total - safe_offset)
        return safe_offset, safe_duration

    return desired_offset, duration


def load_waveform(
    filepath: str,
    offset: float,
    duration: float,
    sr: int,
) -> Optional[tuple[np.ndarray, int]]:
    """Loads, windows, and loudness-normalizes a track for analysis.

    Returns None if the file can't be read or yields under 1 second of
    audio after windowing — caller decides how to log/handle that
    (see storage/ for the failure-report pattern from the notebook).
    """
    safe_offset, safe_duration = get_safe_window(filepath, offset, duration)
    try:
        print(f"Processing: {filepath}")
        y, sr_out = librosa.load(filepath,
                                 offset=safe_offset,
                                 duration=safe_duration, sr=sr, mono=True)
    except Exception as e:
        print("Exception: ", e)
        return None

    if len(y) < sr_out:  # under 1 second of audio
        return None

    y = librosa.util.normalize(y)
    return y, sr_out
