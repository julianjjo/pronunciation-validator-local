#!/usr/bin/env python3
"""Quick CLI for testing the pipeline without the web UI."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.pipeline import PronunciationPipeline


def main() -> int:
    p = argparse.ArgumentParser(description="Local English pronunciation validator (CLI)")
    p.add_argument("audio", type=Path, help="Path to WAV/FLAC/OGG file")
    p.add_argument("text", type=str, help="Phrase or word to practice")
    p.add_argument("--backend", choices=["allosaurus", "wav2vec2"], default="allosaurus")
    p.add_argument("--device", default="auto", help="cpu | cuda | auto")
    p.add_argument("--whisper-model", default="base.en")
    p.add_argument("--no-denoise", action="store_true")
    args = p.parse_args()

    if not args.audio.exists():
        print(f"audio file not found: {args.audio}", file=sys.stderr)
        return 1

    pipe = PronunciationPipeline(
        backend_name=args.backend,
        asr_model=args.whisper_model,
        device_pref=args.device,
    )
    result = pipe.run(args.audio, args.text, denoise=not args.no_denoise)
    payload = {
        "target_text": result.target_text,
        "detected_text": result.detected_text,
        "backend": result.backend,
        "backend_error": result.backend_error,
        "score": result.score.score,
        "words": [
            {"word": w.word, "score": w.score, "notes": w.notes,
             "expected_ipa": w.expected_ipa, "detected_ipa": w.detected_ipa}
            for w in result.score.words
        ],
        "expected_ipa_phrase": result.expected_ipa_phrase,
        "detected_ipa_phrase": result.detected_ipa_phrase,
        "elapsed_ms": result.elapsed_ms,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
