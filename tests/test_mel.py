import numpy as np

from tr4ck_f1nd3r.features.mel import MEL, mel_path, save_mel


def test_mel_is_saved_with_expected_shape(tmp_path):
    y = np.sin(2 * np.pi * 55 * np.arange(MEL["sr"] * 2) / MEL["sr"]).astype(np.float32)
    out = mel_path(tmp_path, 1, 123)

    save_mel(out, y)

    mel = np.load(out)
    assert mel.shape[0] == MEL["n_mels"]
    assert mel.dtype == np.float16
    assert np.isfinite(mel).all()
    assert not list(out.parent.glob("*.tmp.npy"))