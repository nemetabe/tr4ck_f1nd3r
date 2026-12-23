"""Beat tracking / tempo features. Two independent estimators —
librosa (fast, always available) and madmom (more robust on
syncopated material, but a genuinely optional dependency).

Real bug fixed here, worth knowing about: in
02_audio_feature_extraction.ipynb, `import madmom` was commented out
at the top of the notebook (`#import madmom`), while
get_madmom_bpm() still called `madmom.features.beats...` further
down, wrapped in a bare `except Exception: return None`. That means
every call to it was silently failing with a NameError — your
existing audio_features.pkl almost certainly has madmom_bpm as NaN
for every single track, not because madmom failed to track beats,
but because it was never actually imported. Worth checking
`df_audio['madmom_bpm'].notna().sum()` on your existing pickle to
confirm.

This version imports it properly behind a try/except ImportError —
same graceful-degradation pattern as essentia elsewhere in this
pipeline — so it's either genuinely working or genuinely absent,
never silently broken.
"""
from typing import Optional

import librosa
import numpy as np

try:
    import madmom
    MADMOM_AVAILABLE = True
except ImportError:
    MADMOM_AVAILABLE = False


def librosa_bpm(y: np.ndarray, sr: int) -> float:
    """Current librosa versions return `tempo` as a 1-element array,
    not a scalar (this changed from the behavior your original
    notebook was written against) — np.asarray(...).item() handles
    both old and new librosa transparently."""
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    return float(np.asarray(tempo).item())


def madmom_bpm(filepath: str, offset: float, duration: float) -> Optional[float]:
    """Beat tracking via madmom's RNN processor. Returns None if
    madmom isn't installed or beat tracking fails — caller should
    treat None as 'unavailable', not zero."""
    if not MADMOM_AVAILABLE:
        return None
    try:
        proc = madmom.features.beats.RNNBeatProcessor()
        act = proc(filepath)
        beats = madmom.features.beats.BeatTrackingProcessor(fps=100)(act)
        if len(beats) < 2:
            return None
        median_interval = np.median(np.diff(beats))
        return float(60.0 / median_interval) if median_interval > 0 else None
    except Exception:
        return None


def bpm_ratio(librosa_estimate: float, rekordbox_bpm: Optional[float]) -> float:
    """High divergence between librosa's estimate and Rekordbox's
    stored BPM flags likely break/IDM material (syncopation confuses
    naive beat trackers)."""
    if rekordbox_bpm and rekordbox_bpm > 0:
        return float(librosa_estimate / rekordbox_bpm)
    return float("nan")
