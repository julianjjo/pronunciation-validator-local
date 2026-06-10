"""Pronunciation guide: espeak-ng TTS and IPA generation for reference."""
from __future__ import annotations

import io
import logging
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .phonemes.expected import ipa_for_text_espeak

LOGGER = logging.getLogger(__name__)


@dataclass
class GuideResult:
    text: str
    ipa: str
    audio_wav: Optional[bytes] = None
    error: Optional[str] = None


def generate_guide(
    text: str,
    voice: str = "en-us",
    bin_path: str = "espeak-ng",
    with_audio: bool = True,
    speed_wpm: int = 150,
) -> GuideResult:
    ipa = ipa_for_text_espeak(text, voice=voice, bin_path=bin_path)
    audio: Optional[bytes] = None
    if with_audio and shutil.which(bin_path):
        try:
            # espeak-ng can't reliably write a wav to stdout (it produces an
            # empty file when redirected). Write to a temp file and read it.
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                result = subprocess.run(
                    [bin_path, "-v", voice, "-s", str(speed_wpm), "-w", str(tmp_path), text],
                    capture_output=True,
                    timeout=15,
                    check=True,
                )
                audio = tmp_path.read_bytes()
            finally:
                try:
                    tmp_path.unlink()
                except Exception:
                    pass
        except subprocess.CalledProcessError as exc:
            return GuideResult(text=text, ipa=ipa, audio_wav=None, error=f"espeak failed: {exc}")
        except Exception as exc:
            return GuideResult(text=text, ipa=ipa, audio_wav=None, error=str(exc))
    if with_audio and shutil.which(bin_path) and not audio:
        return GuideResult(text=text, ipa=ipa, audio_wav=None, error="no espeak audio output")
    return GuideResult(text=text, ipa=ipa, audio_wav=audio)


def audio_duration_ms(wav_bytes: bytes) -> int:
    if not wav_bytes:
        return 0
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or 22050
            return int(1000 * frames / rate)
    except Exception:
        return 0
