"""Allosaurus phoneme recognizer (CPU-friendly, ~250MB model).

Uses the v1.0.x API: ``Recognizer.recognize(filename, lang_id='eng', topk=1, emit=1.0)``.

Key notes from the Allosaurus v1.0 README (important!):

- ``emit`` semantics are **inverted** from intuition: ``emit=1.0`` is the
  default and emits the most phones. ``emit>1.0`` emits even more phones,
  ``emit<1.0`` emits fewer. We default to ``1.0`` to mirror the official CLI.
- ``lang_id='eng'`` uses the English-specific phone inventory (~66 phones)
  which is much cleaner than the universal ``'ipa'`` inventory (~230 phones)
  for English audio.
- The English-only model ``eng2102`` exists and is recommended, but it does
  **not** auto-download. Run ``python -m allosaurus.bin.download_model -m
  eng2102`` once, or use our helper: ``python scripts/download_allosaurus.py
  eng2102``.

Only WAV inputs are supported, so the pipeline converts everything to WAV
before reaching this backend.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

from .base import PhonemeBackend, PhonemeResult, RecognitionResult

LOGGER = logging.getLogger(__name__)

_MODEL = None
_MODEL_NAME: str | None = None

DEFAULT_EMIT = 1.0  # per Allosaurus README: 1.0 is default, >1 emits more, <1 emits fewer
DEFAULT_LANG_ID = "eng"  # English-specific inventory (~66 phones, cleaner than 'ipa')
DEFAULT_MODEL = os.getenv("PRONUNCE_ALLOSAURUS_MODEL", "latest")


def _load_model(model_name: str | None = None):
    global _MODEL, _MODEL_NAME
    name = model_name or DEFAULT_MODEL
    if _MODEL is not None and _MODEL_NAME == name:
        return _MODEL
    try:
        from allosaurus.app import read_recognizer  # type: ignore

        _MODEL = read_recognizer(name)
        _MODEL_NAME = name
        LOGGER.info("Allosaurus model loaded: %s", name)
    except Exception as exc:
        LOGGER.warning("Allosaurus model %r failed to load: %s", name, exc)
        _MODEL = None
        _MODEL_NAME = None
    return _MODEL


class AllosaurusBackend(PhonemeBackend):
    name = "allosaurus"

    def __init__(
        self,
        lang_id: str = DEFAULT_LANG_ID,
        emit: float = DEFAULT_EMIT,
        model_name: str | None = None,
    ) -> None:
        self.lang_id = lang_id
        self.emit = emit
        self.model_name = model_name or DEFAULT_MODEL

    def is_available(self) -> bool:
        return _load_model(self.model_name) is not None

    def warmup(self) -> None:
        _load_model(self.model_name)

    def recognize(self, audio_path: Path) -> RecognitionResult:
        model = _load_model(self.model_name)
        if model is None:
            return RecognitionResult(
                backend=self.name,
                error=(
                    "Allosaurus is not installed or the requested model is missing. "
                    f"Tried model: {self.model_name!r}. "
                    "Install: pip install allosaurus. "
                    "To use 'eng2102' first run: "
                    "python -m allosaurus.bin.download_model -m eng2102 "
                    "(or: python scripts/download_allosaurus.py eng2102)"
                ),
            )
        if not audio_path.exists():
            return RecognitionResult(backend=self.name, error=f"file not found: {audio_path}")
        if audio_path.suffix.lower() != ".wav":
            return RecognitionResult(
                backend=self.name,
                error=f"Allosaurus only accepts .wav (got {audio_path.suffix!r})",
            )

        duration = 0.0
        try:
            import soundfile as sf  # type: ignore

            info = sf.info(str(audio_path))
            duration = float(info.frames) / float(info.samplerate or 16000)
        except Exception:
            pass

        if duration < 0.2:
            return RecognitionResult(
                backend=self.name,
                error=f"audio too short ({duration:.2f}s) for Allosaurus",
            )

        try:
            t0 = time.time()
            outputs: list[Any] = list(
                model.recognize(
                    str(audio_path),
                    lang_id=self.lang_id,
                    topk=1,
                    emit=self.emit,
                )
            )
            infer_time = time.time() - t0
        except Exception as exc:
            return RecognitionResult(backend=self.name, error=f"allosaurus failed: {exc}")

        if outputs and not isinstance(outputs[0], str):
            outputs = [str(x) for x in outputs]
        outputs = [p for p in outputs if p and p.strip()]
        flat = "".join(outputs)

        phonemes = [
            PhonemeResult(phoneme=ph, start=0.0, end=duration, confidence=1.0)
            for ph in outputs
        ]
        if phonemes and duration > 0:
            n = max(len(phonemes), 1)
            for i, ph in enumerate(phonemes):
                ph.start = (i / n) * duration
                ph.end = ((i + 1) / n) * duration

        return RecognitionResult(
            backend=self.name,
            phonemes=phonemes,
            raw_ipa=flat,
            sample_rate=16000,
            duration=duration or infer_time,
        )
