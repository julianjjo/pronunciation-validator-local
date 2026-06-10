"""End-to-end pipeline: audio + target text -> score + guide + alignment."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .aligner import align
from .asr import ASR
from .backends.base import PhonemeBackend, RecognitionResult
from .backends.factory import build_backend
from .config import get_settings
from .guide import generate_guide
from .phonemes.expected import expected_for_text
from .preprocess import preprocess
from .scorer import ScoreResult, score

LOGGER = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    target_text: str
    detected_text: str
    score: ScoreResult
    recognized_phonemes: list[str] = field(default_factory=list)
    raw_ipa: str = ""
    expected_ipa_phrase: str = ""
    detected_ipa_phrase: str = ""
    backend: str = ""
    backend_error: Optional[str] = None
    asr_language: str = ""
    asr_language_probability: float = 0.0
    duration_sec: float = 0.0
    input_duration_sec: float = 0.0
    elapsed_ms: int = 0
    reference_ipa: str = ""
    reference_audio: Optional[bytes] = None
    reference_error: Optional[str] = None


class PronunciationPipeline:
    def __init__(
        self,
        backend_name: str = "allosaurus",
        asr_model: Optional[str] = None,
        wav2vec2_model: Optional[str] = None,
        device_pref: str = "auto",
        espeak_voice: Optional[str] = None,
    ) -> None:
        settings = get_settings()
        self.backend_name = backend_name
        self.backend: PhonemeBackend = build_backend(
            backend_name, model_id=wav2vec2_model, device_pref=device_pref
        )
        self.asr = ASR(
            model_size=asr_model or settings.whisper_model,
            device_pref=device_pref,
        )
        self.espeak_voice = espeak_voice or settings.espeak_voice

    def warmup(self) -> None:
        try:
            self.backend.warmup()
        except Exception:
            pass
        try:
            self.asr.is_available()
        except Exception:
            pass

    def run(
        self,
        audio_path: Path,
        target_text: str,
        *,
        denoise: bool = True,
        include_reference_audio: bool = True,
    ) -> PipelineResult:
        start = time.time()
        target_text = (target_text or "").strip()
        # Measure original input duration (in seconds).
        try:
            import soundfile as sf  # type: ignore

            info = sf.info(str(audio_path))
            input_duration = float(info.frames) / float(info.samplerate or 16000)
        except Exception:
            input_duration = 0.0
        cleaned = preprocess(audio_path, denoise_audio=denoise)
        LOGGER.info(
            "pipeline: target=%r input=%.2fs cleaned=%s denoise=%s",
            target_text, input_duration, cleaned.name, denoise,
        )
        try:
            asr_result = self.asr.transcribe(cleaned)
        except Exception as exc:
            asr_result = None  # type: ignore
            asr_error = str(exc)
        else:
            asr_error = asr_result.error

        try:
            recognition: RecognitionResult = self.backend.recognize(cleaned)
        except Exception as exc:
            recognition = RecognitionResult(
                backend=self.backend_name, error=f"backend crashed: {exc}"
            )
        LOGGER.info(
            "backend %s returned %d phonemes (raw=%r, error=%s)",
            recognition.backend, len(recognition.phonemes),
            recognition.raw_ipa[:60], recognition.error,
        )

        expected_words = expected_for_text(target_text, voice=self.espeak_voice)
        alignments = align(expected_words, recognition, asr=asr_result)
        score_res = score(
            alignments,
            expected_text=target_text,
            detected_text=(asr_result.text if asr_result else ""),
            backend_error=recognition.error,
            detected_phonemes_total=len(recognition.phonemes),
        )

        from .phonemes.expected import ipa_for_text_espeak

        ref = generate_guide(
            target_text,
            voice=self.espeak_voice,
            with_audio=include_reference_audio,
        )

        elapsed_ms = int((time.time() - start) * 1000)
        return PipelineResult(
            target_text=target_text,
            detected_text=(asr_result.text if asr_result else ""),
            score=score_res,
            recognized_phonemes=recognition.phoneme_sequence,
            raw_ipa=recognition.raw_ipa,
            expected_ipa_phrase=ipa_for_text_espeak(target_text, voice=self.espeak_voice),
            detected_ipa_phrase=recognition.raw_ipa,
            backend=self.backend_name,
            backend_error=recognition.error,
            asr_language=(asr_result.language if asr_result else ""),
            asr_language_probability=(asr_result.language_probability if asr_result else 0.0),
            duration_sec=recognition.duration,
            input_duration_sec=input_duration,
            elapsed_ms=elapsed_ms,
            reference_ipa=ref.ipa,
            reference_audio=ref.audio_wav,
            reference_error=ref.error,
        )
