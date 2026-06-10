"""FastAPI app: serve UI + endpoints for pronunciation practice."""
from __future__ import annotations

import base64
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from app.config import (
    backend_available,
    get_settings,
    has_torch_cuda,
    list_backends as cfg_list_backends,
    which_espeak,
)
from app.backends.factory import recommend_backend
from app.guide import generate_guide
from app.pipeline import PronunciationPipeline

LOGGER = logging.getLogger("local-pronunce")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

WEB_DIR = Path(__file__).resolve().parent
TEMPLATES = Jinja2Templates(directory=str(WEB_DIR / "templates"))

_PIPELINES: dict[str, PronunciationPipeline] = {}


def _get_pipeline(backend: str) -> PronunciationPipeline:
    if backend not in _PIPELINES:
        if not backend_available(backend):  # type: ignore[arg-type]
            raise HTTPException(
                status_code=400,
                detail=f"backend {backend!r} not installed in this environment",
            )
        _PIPELINES[backend] = PronunciationPipeline(backend_name=backend)
    return _PIPELINES[backend]


@asynccontextmanager
async def lifespan(_: FastAPI):
    LOGGER.info("Starting local-pronunce web app")
    yield
    LOGGER.info("Shutting down local-pronunce web app")


settings = get_settings()
app = FastAPI(
    title="local-pronunce",
    description="Local English pronunciation validator (offline, open source)",
    version="0.1.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return TEMPLATES.TemplateResponse(request, "index.html")


@app.get("/api/backends")
def api_backends() -> dict:
    items = cfg_list_backends()
    cuda = has_torch_cuda()
    espeak = which_espeak()
    recommended = recommend_backend(cuda)
    return {
        "backends": items,
        "cuda_available": cuda,
        "recommended_backend": recommended,
        "espeak_available": bool(espeak),
        "whisper_model": settings.whisper_model,
        "wav2vec2_model": settings.wav2vec2_model,
        "espeak_voice": settings.espeak_voice,
    }


@app.get("/api/reference")
def api_reference(text: str = Query(...), voice: Optional[str] = None) -> Response:
    if not text.strip():
        raise HTTPException(status_code=400, detail="text is required")
    g = generate_guide(text, voice=voice or settings.espeak_voice, with_audio=True)
    if g.audio_wav:
        return Response(content=g.audio_wav, media_type="audio/wav")
    raise HTTPException(status_code=500, detail=g.error or "no audio generated")


@app.post("/api/practice")
async def api_practice(
    audio: UploadFile = File(...),
    text: str = Form(...),
    backend: str = Form("allosaurus"),
    denoise: bool = Form(True),
) -> JSONResponse:
    text = (text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    if backend not in ("allosaurus", "wav2vec2"):
        raise HTTPException(status_code=400, detail=f"unknown backend: {backend!r}")

    suffix = Path(audio.filename or "audio.webm").suffix or ".webm"
    tmp_dir = Path(tempfile.gettempdir()) / "local-pronunce"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time() * 1000)
    in_path = tmp_dir / f"in_{stamp}{suffix}"
    out_path = tmp_dir / f"in_{stamp}.wav"
    in_path.write_bytes(await audio.read())
    try:
        if suffix.lower() == ".wav":
            work_path = in_path
        else:
            from app.preprocess import convert_to_wav_16k

            try:
                work_path = convert_to_wav_16k(in_path, out_path)
            except Exception as exc:
                raise HTTPException(
                    status_code=400, detail=f"audio conversion failed: {exc}"
                )
        pipeline = _get_pipeline(backend)
        result = pipeline.run(work_path, text, denoise=denoise, include_reference_audio=True)
    finally:
        try:
            in_path.unlink(missing_ok=True)
            out_path.unlink(missing_ok=True)
        except Exception:
            pass

    payload = {
        "target_text": result.target_text,
        "detected_text": result.detected_text,
        "backend": result.backend,
        "backend_error": result.backend_error,
        "duration_sec": result.duration_sec,
        "input_duration_sec": result.input_duration_sec,
        "elapsed_ms": result.elapsed_ms,
        "asr_language": result.asr_language,
        "asr_language_probability": result.asr_language_probability,
        "expected_ipa_phrase": result.expected_ipa_phrase,
        "detected_ipa_phrase": result.detected_ipa_phrase,
        "reference_ipa": result.reference_ipa,
        "recognized_phonemes": result.recognized_phonemes,
        "score": {
            "score": result.score.score,
            "expected_text": result.score.expected_text,
            "detected_text": result.score.detected_text,
            "notes": result.score.notes,
            "words": [
                {
                    "word": w.word,
                    "score": w.score,
                    "asr_match": w.asr_match,
                    "asr_probability": w.asr_probability,
                    "similarity": w.similarity,
                    "notes": w.notes,
                    "expected_ipa": w.expected_ipa,
                    "detected_ipa": w.detected_ipa,
                }
                for w in result.score.words
            ],
        },
    }
    if result.reference_audio:
        payload["reference_audio_b64"] = base64.b64encode(result.reference_audio).decode("ascii")
    return JSONResponse(payload)


def run() -> None:
    """Entry point for `python -m web.main`."""
    import uvicorn

    host = os.getenv("PRONUNCE_HOST", "127.0.0.1")
    port = int(os.getenv("PRONUNCE_PORT", "8000"))
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    run()
