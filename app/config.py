"""Runtime configuration: selects backend and exposes availability."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

BackendName = Literal["allosaurus", "wav2vec2"]


@dataclass(frozen=True)
class Settings:
    whisper_model: str = os.getenv("PRONUNCE_WHISPER_MODEL", "base.en")
    whisper_device: str = os.getenv("PRONUNCE_WHISPER_DEVICE", "auto")
    whisper_compute: str = os.getenv("PRONUNCE_WHISPER_COMPUTE", "auto")
    wav2vec2_model: str = os.getenv(
        "PRONUNCE_WAV2VEC2_MODEL", "facebook/wav2vec2-lv-60-espeak-cv-ft"
    )
    wav2vec2_device: str = os.getenv("PRONUNCE_WAV2VEC2_DEVICE", "auto")
    sample_rate: int = 16000
    espeak_voice: str = os.getenv("PRONUNCE_ESPEAK_VOICE", "en-us")
    espeak_ng_path: str = os.getenv("PRONUNCE_ESPEAK_BIN", "espeak-ng")
    data_dir: str = os.getenv("PRONUNCE_DATA_DIR", "data")
    cors_origins: tuple[str, ...] = ("*",)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def which_espeak() -> str | None:
    return shutil.which(get_settings().espeak_ng_path)


def has_torch_cuda() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def backend_available(name: BackendName) -> bool:
    if name == "allosaurus":
        try:
            import allosaurus  # type: ignore  # noqa: F401

            return True
        except Exception:
            return False
    if name == "wav2vec2":
        try:
            import transformers  # type: ignore  # noqa: F401
            import torch  # type: ignore  # noqa: F401

            return True
        except Exception:
            return False
    return False


def list_backends() -> list[dict]:
    out: list[dict] = []
    for name in ("allosaurus", "wav2vec2"):
        out.append(
            {
                "name": name,
                "available": backend_available(name),  # type: ignore[arg-type]
            }
        )
    return out
