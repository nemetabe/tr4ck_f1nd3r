import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tr4ck_f1nd3r.api import app as app_module
from tr4ck_f1nd3r.api import waveform
from tr4ck_f1nd3r.api.app import create_app
from tr4ck_f1nd3r.api.library import Library
from tr4ck_f1nd3r.storage.repository import ArtifactRepository

AUDIO = bytes(range(200))


@pytest.fixture
def client(tmp_path):
    (tmp_path / "a.flac").write_bytes(AUDIO)
    (tmp_path / "share").mkdir()
    (tmp_path / "share" / "a.EXT").touch()
    repo = ArtifactRepository(tmp_path / "processed", tmp_path / "cache")
    repo.save_csv(pd.DataFrame({
        "id": [1, 2], "bpm": [13450, 9000], "key": ["8A", None],
        "duration_sec": [300, 200],
        "file_path": [str(tmp_path / "a.flac"), "/gone.mp3"],
        "analysis_path": ["/a.DAT", None],
    }), "rekordbox_tracks.csv")
    repo.save_csv(pd.DataFrame({
        "mix_id": ["dj/A/01 REC-2026-12-28.cue"] * 2 + ["dj/B/01 REC-2026-12-30.cue"],
        "position": [2, 1, 1], "start_sec": [66, 1, 0],
        "artist": [None, "Moy", "x"], "title": ["b", "a", "c"],
        "track_id": pd.array([None, 1, 2], dtype="Int64"),
    }), "mixes.csv")
    library = Library(repo, tmp_path / "share")
    return TestClient(create_app(library), base_url="http://127.0.0.1")


def test_mixes_are_listed_newest_first(client):
    mixes = client.get("/api/mixes").json()
    assert [m["title"] for m in mixes] == ["REC-2026-12-30", "REC-2026-12-28"]
    assert mixes[1]["track_count"] == 2


def test_mix_has_tracks_in_order_with_library_details(client):
    key = client.get("/api/mixes").json()[1]["key"]
    first, second = client.get(f"/api/mixes/{key}").json()["tracks"]
    assert (first["track_id"], first["bpm"], first["key"]) == (1, 134.5, "8A")
    assert second["track_id"] is None and second["bpm"] is None


def test_audio_supports_seeking(client):
    response = client.get("/api/tracks/1/audio", headers={"Range": "bytes=10-19"})
    assert response.status_code == 206
    assert response.content == AUDIO[10:20]
    assert response.headers["content-type"] == "audio/flac"


def test_waveform_has_one_colour_per_column(client, monkeypatch):
    class Fake:
        tag_types = ("PWV4",)

        def get(self, tag):
            return (np.array([[3, 9], [7, 2]]), np.full((2, 2, 3), 300), None)

    monkeypatch.setattr(waveform.AnlzFile, "parse_file", lambda path: Fake())
    body = client.get("/api/tracks/1/waveform").json()
    assert body["heights"] == [9, 7]
    assert body["colors"] == [[255, 255, 255]] * 2


@pytest.mark.parametrize("url", [
    "/api/mixes/nope", "/api/tracks/99/audio", "/api/tracks/99/waveform",
    "/api/tracks/2/audio", "/api/tracks/2/waveform",
])
def test_unknown_or_missing_is_404(client, url):
    assert client.get(url).status_code == 404


def test_waveform_file_without_colour_is_404(client, monkeypatch):
    def no_colour(path):
        raise KeyError("PWV4")

    monkeypatch.setattr(app_module, "read_overview", no_colour)
    assert client.get("/api/tracks/1/waveform").status_code == 404


def test_other_host_names_are_refused(client):
    response = client.get("/api/mixes", headers={"Host": "evil.example"})
    assert response.status_code == 400
