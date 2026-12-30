import unicodedata

import pandas as pd

from tr4ck_f1nd3r.ingest.cue_reader import load_mixes, parse_cue

CUE = '''REM DATE 2026-12-28 04:35 AM
TITLE "REC-2026-12-28"
PERFORMER "dj"
FILE "01 REC.wav" WAVE
\tTRACK 01 AUDIO
\t\tTITLE "One "Live" Mix"
\t\tPERFORMER ""
\t\tFILE "/music/caf\u00e9.flac" WAVE
\t\tINDEX 01 00:00:01
\tTRACK 02 AUDIO
\t\tTITLE "Two"
\t\tPERFORMER "Moy"
\t\tFILE "/music/gone.mp3" WAVE
\t\tINDEX 01 01:01:06
'''.replace("\n", "\r\n")


def test_index_is_hours_minutes_seconds():
    assert [t["start_sec"] for t in parse_cue(CUE)] == [1, 3666]


def test_header_is_not_a_track_and_quotes_survive():
    first, second = parse_cue(CUE)
    assert first["title"] == 'One "Live" Mix'
    assert first["artist"] is None
    assert second["artist"] == "Moy"


def test_mixes_match_library_by_path(tmp_path):
    (tmp_path / "set").mkdir()
    (tmp_path / "set" / "rec.cue").write_text(CUE, encoding="utf-8", newline="")
    tracks = pd.DataFrame({
        "id": [7],
        "file_path": [unicodedata.normalize("NFD", "/music/caf\u00e9.flac")],
    })

    mixes = load_mixes(tmp_path, tracks)

    assert mixes["mix_id"].unique().tolist() == ["set/rec.cue"]
    assert mixes["track_id"].iloc[0] == 7
    assert pd.isna(mixes["track_id"].iloc[1])


def test_missing_folder_gives_empty_table(tmp_path):
    tracks = pd.DataFrame({"id": [], "file_path": []})
    assert load_mixes(tmp_path / "nope", tracks).empty
