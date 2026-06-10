"""ASR wrapper around faster-whisper."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

LOGGER = logging.getLogger(__name__)


@dataclass
class WordToken:
    text: str
    start: float
    end: float
    probability: float


@dataclass
class ASRResult:
    text: str
    language: str
    language_probability: float
    words: list[WordToken] = field(default_factory=list)
    error: Optional[str] = None


_MODEL = None


def _resolve_device(pref: str = "auto") -> str:
    if pref in ("cuda", "cpu"):
        return pref
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _resolve_compute(pref: str = "auto", device: str = "cpu") -> str:
    if pref in ("int8", "int8_float16", "float16", "float32"):
        return pref
    return "float16" if device == "cuda" else "int8"


def _load(model_size: str, device_pref: str, compute_pref: str):
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except Exception as exc:
        LOGGER.warning("faster-whisper not available: %s", exc)
        return None
    device = _resolve_device(device_pref)
    compute = _resolve_compute(compute_pref, device)
    try:
        _MODEL = WhisperModel(model_size, device=device, compute_type=compute)
    except Exception as exc:
        LOGGER.warning("Whisper model load failed (%s): %s", model_size, exc)
        _MODEL = None
    return _MODEL


class ASR:
    def __init__(self, model_size: str = "base.en", device_pref: str = "auto", compute_pref: str = "auto") -> None:
        self.model_size = model_size
        self.device_pref = device_pref
        self.compute_pref = compute_pref

    def is_available(self) -> bool:
        return _load(self.model_size, self.device_pref, self.compute_pref) is not None

    def transcribe(self, audio_path: Path, language: str = "en") -> ASRResult:
        model = _load(self.model_size, self.device_pref, self.compute_pref)
        if model is None:
            return ASRResult(
                text="",
                language=language,
                language_probability=0.0,
                error="faster-whisper model not loaded",
            )
        try:
            segments, info = model.transcribe(
                str(audio_path),
                language=language,
                word_timestamps=True,
                vad_filter=True,
            )
            text_parts: list[str] = []
            words: list[WordToken] = []
            for seg in segments:
                text_parts.append(seg.text)
                if seg.words:
                    for w in seg.words:
                        words.append(
                            WordToken(
                                text=w.word.strip(),
                                start=float(w.start or 0.0),
                                end=float(w.end or 0.0),
                                probability=float(w.probability or 0.0),
                            )
                        )
            return ASRResult(
                text=" ".join(t.strip() for t in text_parts).strip(),
                language=info.language,
                language_probability=float(info.language_probability),
                words=words,
            )
        except Exception as exc:
            return ASRResult(
                text="",
                language=language,
                language_probability=0.0,
                error=f"transcribe failed: {exc}",
            )
