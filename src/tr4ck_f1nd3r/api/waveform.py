"""Rekordbox's own colour overview of a track, so nothing is analysed here."""
from pathlib import Path

from pyrekordbox import AnlzFile

MAX_HEIGHT = 127


def read_overview(path: Path) -> dict:
    """1200 columns across the whole track.

    heights run from 0 to MAX_HEIGHT, colors are [r, g, b] from 0 to 255.
    Raises KeyError if the file has no colour overview.
    """
    analysis = AnlzFile.parse_file(path)
    if "PWV4" not in analysis.tag_types:
        raise KeyError("PWV4")
    heights, colors, _ = analysis.get("PWV4")
    return {
        "max_height": MAX_HEIGHT,
        "heights": heights.max(axis=1).tolist(),
        "colors": colors[:, 1].clip(0, 255).tolist(),
    }
