"""Combines every feature group into the ~55-value row per track.

Takes an already-loaded, already-windowed waveform — see
convert/decoder.py for how it got that way. This function doesn't
know or care what file format the original audio was; that concern
was resolved one layer down. Ported and restructured from the single
extract_features() function in 02_audio_feature_extraction.ipynb,
which previously did decoding + windowing + feature computation all
in one place.
"""
from typing import Optional
import numpy as np

from .domain_features import (
    hf_texture,
    mid_frequency_weight,
    rhythmic_regularity,
    spectral_flux,
    sub_bass_ratio,
)
from .rhythm import bpm_ratio, librosa_bpm, madmom_bpm
from .spectral import (
    extract_chroma_features,
    extract_energy_features,
    extract_mfcc_features,
    extract_onset_features,
    extract_spectral_shape_features,
)


def extract_features(
    y: np.ndarray,
    sr: int,
    filepath: str,
    offset: float,
    duration: float,
    rekordbox_bpm: Optional[float] = None,
) -> dict[str, float]:
    """
    Feature groups (~55 total):
      MFCC (26) + spectral shape (4) + energy (3) + chroma (12)
      + onset (2) + domain-specific (5) + beat tracking (3)

    filepath/offset/duration are only needed here for madmom, which
    re-reads the file itself rather than accepting a waveform array —
    a quirk of its API, not this pipeline's design.
    """
    feats: dict[str, float] = {}
    feats.update(extract_mfcc_features(y, sr))
    feats.update(extract_spectral_shape_features(y, sr))
    feats.update(extract_energy_features(y))
    feats.update(extract_chroma_features(y, sr))
    feats.update(extract_onset_features(y, sr))

    feats["mid_frequency_weight"] = mid_frequency_weight(y, sr)
    feats["sub_bass_ratio"] = sub_bass_ratio(y, sr)
    feats["hf_texture"] = hf_texture(y, sr)
    feats["spectral_flux"] = spectral_flux(y, sr)
    feats["rhythmic_regularity"] = rhythmic_regularity(y, sr)

    lb_bpm = librosa_bpm(y, sr)
    feats["librosa_bpm"] = lb_bpm
    mm_bpm = madmom_bpm(filepath, offset, duration)
    feats["madmom_bpm"] = float(mm_bpm) if mm_bpm is not None else float("nan")
    feats["bpm_ratio_librosa_rb"] = bpm_ratio(lb_bpm, rekordbox_bpm)

    return feats
