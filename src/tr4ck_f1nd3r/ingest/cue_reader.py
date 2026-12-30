"""Reads the cue sheets Rekordbox writes next to each recorded mix.

Each entry names the source file by its full path, so tracks are matched
to the library by path rather than by guessing from artist and title.
"""
import re
import unicodedata
from pathlib import Path

import pandas as pd

MIX_COLS = ["mix_id", "position", "start_sec", "artist", "title",
            "file_path", "track_id"]

_FIELD = re.compile(r'(TITLE|PERFORMER|FILE)\s+"(.*)"')
_INDEX = re.compile(r"INDEX 01 (\d+):(\d+):(\d+)")


def parse_cue(text: str) -> list[dict]:
    """One dict per track. Rekordbox writes INDEX times as HH:MM:SS, not
    the MM:SS:FF of the cue standard."""
    tracks: list[dict] = []
    for line in map(str.strip, text.splitlines()):
        if re.match(r"TRACK \d+", line):
            tracks.append({"position": len(tracks) + 1, "start_sec": None,
                           "artist": None, "title": None, "file_path": None})
        elif not tracks:
            continue  # header lines describe the mix itself
        elif m := _FIELD.match(line):
            key = {"TITLE": "title", "PERFORMER": "artist",
                   "FILE": "file_path"}[m[1]]
            tracks[-1][key] = m[2] or None
        elif m := _INDEX.match(line):
            h, mins, secs = map(int, m.groups())
            tracks[-1]["start_sec"] = h * 3600 + mins * 60 + secs
    return tracks


def _path_key(path: str) -> str:
    # macOS may spell accented characters two ways for the same file
    return unicodedata.normalize("NFC", path)


def load_mixes(recordings: Path, tracks: pd.DataFrame) -> pd.DataFrame:
    """Every track of every recorded mix below `recordings`.

    mix_id is the cue sheet's path relative to `recordings`. track_id is
    empty when the file is no longer in the library.
    """
    ids = {_path_key(p): i for p, i in zip(tracks["file_path"], tracks["id"])}
    rows = []
    for cue in sorted(Path(recordings).rglob("*.cue")):
        for track in parse_cue(cue.read_text(encoding="utf-8-sig")):
            path = track["file_path"]
            rows.append({
                "mix_id": cue.relative_to(recordings).as_posix(),
                **track,
                "track_id": ids.get(_path_key(path)) if path else None,
            })
    df = pd.DataFrame(rows, columns=MIX_COLS)
    df["track_id"] = df["track_id"].astype("Int64")
    return df
