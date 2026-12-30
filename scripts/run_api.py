"""Serve recorded mixes, waveforms and audio to the client on this machine.

    python scripts/run_api.py

Requires run_ingest.py to have run. Restart it after a new ingest.
"""
import argparse
from pathlib import Path

import uvicorn
from pyrekordbox import get_config

from tr4ck_f1nd3r.api.app import create_app
from tr4ck_f1nd3r.api.library import Library
from tr4ck_f1nd3r.storage.repository import ArtifactRepository


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    repo = ArtifactRepository(args.data / "processed", args.data / "cache")
    analysis_root = Path(get_config("rekordbox7")["db_dir"]) / "share"
    # loopback only: this serves your music files
    uvicorn.run(create_app(Library(repo, analysis_root)),
                host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
