"""Local preview API: recorded mixes, waveforms and audio.

Files are only ever looked up by track id. No endpoint takes a path, so a
browser cannot ask for anything outside the library.
"""
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from tr4ck_f1nd3r.api.library import Library
from tr4ck_f1nd3r.api.waveform import read_overview

AUDIO_TYPES = {".mp3": "audio/mpeg", ".flac": "audio/flac", ".wav": "audio/wav",
               ".m4a": "audio/mp4", ".aif": "audio/aiff", ".aiff": "audio/aiff"}


def create_app(library: Library) -> FastAPI:
    app = FastAPI(title="tr4ck_f1nd3r preview")
    # stops other websites from reaching this API through a rebound domain
    app.add_middleware(TrustedHostMiddleware,
                       allowed_hosts=["localhost", "127.0.0.1"])

    def find(lookup, track_id: int) -> Path:
        try:
            return lookup(track_id)
        except KeyError:
            raise HTTPException(404, "Unknown track") from None
        except FileNotFoundError:
            raise HTTPException(404, "File is missing on disk") from None

    @app.get("/api/mixes")
    def mixes() -> list[dict]:
        return library.mixes()

    @app.get("/api/mixes/{key}")
    def mix(key: str) -> dict:
        try:
            return library.mix(key)
        except KeyError:
            raise HTTPException(404, "Unknown mix") from None

    @app.get("/api/tracks/{track_id}/waveform")
    def waveform(track_id: int, response: Response) -> dict:
        path = find(library.waveform_file, track_id)
        try:
            overview = read_overview(path)
        except KeyError:
            raise HTTPException(404, "No colour waveform") from None
        response.headers["Cache-Control"] = "private, max-age=3600"
        return overview

    @app.get("/api/tracks/{track_id}/audio")
    def audio(track_id: int) -> FileResponse:
        path = find(library.audio_file, track_id)
        return FileResponse(path, media_type=AUDIO_TYPES.get(path.suffix.lower()))

    return app
