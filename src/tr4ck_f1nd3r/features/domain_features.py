"""Hand-designed spectral discriminators for this library's genre
spread (EBM / electro / break / IDM). Kept separate from spectral.py
because these were purpose-built for this project, not generic
audio-analysis features — worth being able to revisit, tune, or drop
them independently as your domain feature inspection (03's section 10)
tells you more about which ones actually discriminate.
Ported as-is from 02_audio_feature_extraction.ipynb.
"""
import librosa
import numpy as np


def mid_frequency_weight(y: np.ndarray, sr: int) -> float:
    """Ratio of energy in 200-800 Hz to total. Primary discriminator
    for EBM/electro (mid-forward) vs IDM (high-texture)."""
    D = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    mask = (freqs >= 200) & (freqs <= 800)
    return float(D[mask, :].sum() / (D.sum() + 1e-8))


def sub_bass_ratio(y: np.ndarray, sr: int) -> float:
    """Ratio of energy below 120 Hz to total. Less discriminating for
    this library so far, per your own notebook's note — kept in the
    vector anyway since it's cheap and may matter for subgenre work later."""
    D = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    mask = freqs < 120
    return float(D[mask, :].sum() / (D.sum() + 1e-8))


def hf_texture(y: np.ndarray, sr: int) -> float:
    """Ratio of energy above 8 kHz. High in IDM (noise, granular
    texture), low in EBM/minimal."""
    D = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    mask = freqs > 8000
    return float(D[mask, :].sum() / (D.sum() + 1e-8))


def spectral_flux(y: np.ndarray, sr: int) -> float:
    """Frame-to-frame spectral change. High in IDM (glitch/stutter),
    low in rigid techno/EBM."""
    D = np.abs(librosa.stft(y))
    return float(np.sqrt(np.mean(np.diff(D, axis=1) ** 2)))


def rhythmic_regularity(y: np.ndarray, sr: int) -> float:
    """Coefficient of variation of inter-onset intervals. Low = rigid
    grid (EBM, electro). High = syncopated (break, IDM). Per your
    original notes, this is the primary discriminator across this
    library's genre spread."""
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr)
    if len(onset_frames) < 3:
        return 0.0
    ioi = np.diff(onset_frames)
    return float(np.std(ioi) / (np.mean(ioi) + 1e-8))
