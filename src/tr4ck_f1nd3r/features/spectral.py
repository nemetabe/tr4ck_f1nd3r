"""General-purpose spectral/timbral features via librosa: MFCC,
spectral shape, energy, chroma, onset strength. The generic half of
the ~55-feature vector — see domain_features.py for the EBM/electro/
IDM-specific discriminators you designed for this library specifically.
Ported from the core extractor in 02_audio_feature_extraction.ipynb.
"""
import librosa
import numpy as np


def extract_mfcc_features(y: np.ndarray,
                          sr: int,
                          n_mfcc: int = 13) -> dict[str, float]:
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    feats = {}
    for i in range(n_mfcc):
        feats[f"mfcc_{i}_mean"] = float(np.mean(mfccs[i]))
        feats[f"mfcc_{i}_std"] = float(np.std(mfccs[i]))
    return feats


def extract_spectral_shape_features(y: np.ndarray,
                                    sr: int) -> dict[str, float]:
    return {
        "spectral_centroid_mean": float(
            np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))),
        "spectral_centroid_std": float(
            np.std(librosa.feature.spectral_centroid(y=y, sr=sr))),
        "spectral_rolloff_mean": float(
            np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))),
        "spectral_bandwidth_mean": float(
            np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))),
    }


def extract_energy_features(y: np.ndarray) -> dict[str, float]:
    return {
        "rms_mean": float(np.mean(librosa.feature.rms(y=y))),
        "rms_std": float(np.std(librosa.feature.rms(y=y))),
        "zcr_mean": float(np.mean(librosa.feature.zero_crossing_rate(y=y))),
    }


def extract_chroma_features(y: np.ndarray, sr: int) -> dict[str, float]:
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    return {f"chroma_{i}_mean": float(np.mean(chroma[i])) for i in range(12)}


def extract_onset_features(y: np.ndarray, sr: int) -> dict[str, float]:
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    return {
        "onset_strength_mean": float(np.mean(onset_env)),
        "onset_strength_std": float(np.std(onset_env)),
    }
