"""Whole-track log-mel cache.
One float16 .npy per track, one folder per parameter set."""
import hashlib
import json
from pathlib import Path

import librosa
import numpy as np

MEL = {"sr": 22050, "n_fft": 2048, "hop_length": 512, "n_mels": 128,
       "window": "full", "normalize": "peak"}
MEL_ID = "mel-" + hashlib.sha1(json
                               .dumps(MEL, sort_keys=True)
                               .encode()).hexdigest()[:8]


def mel_path(root: Path, track_id: int, file_size: int) -> Path:
    # the size is in the name so that a replaced file is recomputed
    return Path(root) / MEL_ID / f"{track_id}-{file_size}.npy"


def log_mel(y: np.ndarray) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y, **{k: MEL[k] for k in ("sr", "n_fft", "hop_length", "n_mels")})
    return librosa.power_to_db(mel, ref=1.0).astype(np.float16)


def save_mel(out: Path, y: np.ndarray) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "params.json").write_text(json.dumps(MEL, indent=2))
    tmp = out.with_name(out.stem + ".tmp.npy")
    np.save(tmp, log_mel(y))
    tmp.replace(out)  # never leaves a half-written file under the real name