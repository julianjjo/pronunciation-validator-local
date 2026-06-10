"""wav2vec2 phoneme recognizer (facebook/wav2vec2-lv-60-espeak-cv-ft).

This is the recommended backend on GPU: it is significantly more accurate
than Allosaurus for English. On CPU it works too but is slower.

Key defaults:

- 16kHz mono audio (resampled automatically if needed).
- Confidence threshold (``min_confidence``) of 0.35 to drop low-probability
  emissions, which is the main source of garbage in the allosaurus output
  the user reported.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

from .base import PhonemeBackend, PhonemeResult, RecognitionResult

LOGGER = logging.getLogger(__name__)


_VOCAB: dict[int, str] | None = None
_PROCESSOR = None
_MODEL = None
_DEVICE = None
_MODEL_ID: str | None = None


def _resolve_device(pref: str = "auto") -> str:
    if pref in ("cuda", "cpu", "mps"):
        return pref
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _load(model_id: str, device_pref: str = "auto"):
    global _VOCAB, _PROCESSOR, _MODEL, _DEVICE, _MODEL_ID
    if _MODEL is not None and _MODEL_ID == model_id and _DEVICE is not None:
        return _PROCESSOR, _MODEL, _VOCAB, _DEVICE
    try:
        import torch  # type: ignore
        from transformers import (  # type: ignore
            Wav2Vec2ForCTC,
            Wav2Vec2Processor,
        )
    except Exception as exc:
        LOGGER.warning("transformers/torch not available: %s", exc)
        return None, None, None, None

    device = _resolve_device(device_pref)
    try:
        processor = Wav2Vec2Processor.from_pretrained(model_id)
        model = Wav2Vec2ForCTC.from_pretrained(model_id)
        model.to(device)
        model.eval()
    except Exception as exc:
        LOGGER.warning("wav2vec2 model load failed: %s", exc)
        return None, None, None, None

    vocab = {int(k): v for k, v in processor.tokenizer.get_vocab().items()}
    inv = {v: k for k, v in vocab.items()}
    _VOCAB = inv
    _PROCESSOR = processor
    _MODEL = model
    _DEVICE = device
    _MODEL_ID = model_id
    LOGGER.info("wav2vec2 model loaded: %s on %s", model_id, device)
    return processor, model, _VOCAB, device


def _get_device() -> str | None:
    return _DEVICE


class Wav2Vec2Backend(PhonemeBackend):
    name = "wav2vec2"

    def __init__(
        self,
        model_id: str | None = None,
        device_pref: str = "auto",
        min_confidence: float = 0.35,
    ) -> None:
        self.model_id = model_id or "facebook/wav2vec2-lv-60-espeak-cv-ft"
        self.device_pref = device_pref
        self.min_confidence = min_confidence

    def is_available(self) -> bool:
        proc, model, vocab, _ = _load(self.model_id, self.device_pref)
        return proc is not None and model is not None and vocab is not None

    def warmup(self) -> None:
        _ = self.is_available()

    def recognize(self, audio_path: Path) -> RecognitionResult:
        try:
            import numpy as np  # type: ignore
            import soundfile as sf  # type: ignore
            import torch  # type: ignore
        except Exception as exc:
            return RecognitionResult(
                backend=self.name,
                error=(
                    f"deps missing ({exc}). "
                    "Install: pip install -r requirements-gpu.txt"
                ),
            )

        proc, model, vocab, device = _load(self.model_id, self.device_pref)
        if proc is None or model is None or vocab is None:
            return RecognitionResult(
                backend=self.name,
                error="wav2vec2 model could not be loaded",
            )

        try:
            waveform, sr = sf.read(str(audio_path), dtype="float32")
        except Exception as exc:
            return RecognitionResult(backend=self.name, error=f"audio read failed: {exc}")

        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        if sr != 16000:
            try:
                import scipy.signal  # type: ignore

                waveform = scipy.signal.resample(waveform, int(len(waveform) * 16000 / sr))
                sr = 16000
            except Exception:
                return RecognitionResult(
                    backend=self.name,
                    error=f"resample from {sr}Hz failed",
                )

        if waveform.size == 0:
            return RecognitionResult(backend=self.name, error="empty audio")

        duration = waveform.shape[0] / sr
        if duration < 0.1:
            return RecognitionResult(
                backend=self.name,
                error=f"audio too short ({duration:.2f}s) for wav2vec2",
            )

        try:
            inputs = proc(
                waveform, sampling_rate=16000, return_tensors="pt", padding=True
            )
            input_values = inputs.input_values.to(device)
            t0 = time.time()
            with torch.no_grad():
                logits = model(input_values).logits
            infer_time = time.time() - t0
            probs = torch.softmax(logits, dim=-1)
            pred_ids = torch.argmax(logits, dim=-1)
            scores = probs.gather(-1, pred_ids.unsqueeze(-1)).squeeze(-1)
            ids = pred_ids[0].cpu().numpy().tolist()
            confidences = scores[0].cpu().numpy().tolist()
        except Exception as exc:
            return RecognitionResult(backend=self.name, error=f"inference failed: {exc}")

        blank_id = getattr(proc.tokenizer, "pad_token_id", None)
        word_delim = "|"

        collapsed: list[PhonemeResult] = []
        prev_id: int | None = None
        for i, pid in enumerate(ids):
            if pid == prev_id:
                continue
            if blank_id is not None and pid == blank_id:
                prev_id = pid
                continue
            tok = vocab.get(pid, "")
            conf = float(confidences[i]) if i < len(confidences) else 0.0
            if conf < self.min_confidence:
                prev_id = pid
                continue
            tok_clean = tok.replace(word_delim, " ").strip()
            if not tok_clean:
                prev_id = pid
                continue
            if collapsed:
                collapsed[-1].end = (i / 16000)
            collapsed.append(
                PhonemeResult(
                    phoneme=tok_clean,
                    start=(i / 16000),
                    end=((i + 1) / 16000),
                    confidence=conf,
                )
            )
            prev_id = pid

        # Some tokens are space-delimited word boundaries; expand them
        expanded: list[PhonemeResult] = []
        for ph in collapsed:
            parts = ph.phoneme.split()
            if not parts:
                continue
            if len(parts) == 1:
                expanded.append(ph)
                continue
            span = max(ph.end - ph.start, 1e-3)
            step = span / len(parts)
            for j, sub in enumerate(parts):
                expanded.append(
                    PhonemeResult(
                        phoneme=sub,
                        start=ph.start + j * step,
                        end=ph.start + (j + 1) * step,
                        confidence=ph.confidence,
                    )
                )

        raw_ipa = "".join(p.phoneme for p in expanded)
        LOGGER.info(
            "wav2vec2 on %s: %d phonemes, raw=%r, infer=%.2fs",
            device, len(expanded), raw_ipa[:60], infer_time,
        )
        return RecognitionResult(
            backend=self.name,
            phonemes=expanded,
            raw_ipa=raw_ipa,
            sample_rate=16000,
            duration=duration,
        )
