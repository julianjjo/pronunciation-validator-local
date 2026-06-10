"""Backend factory and registry."""
from __future__ import annotations

import logging
from typing import Optional

from .base import PhonemeBackend  # noqa: F401  (re-exported)
from .allosaurus_b import AllosaurusBackend
from .wav2vec2_b import Wav2Vec2Backend

LOGGER = logging.getLogger(__name__)

_REGISTRY: dict[str, type[PhonemeBackend]] = {
    "allosaurus": AllosaurusBackend,
    "wav2vec2": Wav2Vec2Backend,
}


def build_backend(
    name: str, *, model_id: Optional[str] = None, device_pref: str = "auto"
) -> PhonemeBackend:
    cls = _REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"Unknown backend: {name!r}. Choose from {list(_REGISTRY)}")
    if name == "wav2vec2":
        return Wav2Vec2Backend(model_id=model_id, device_pref=device_pref)
    if name == "allosaurus":
        return AllosaurusBackend()
    return cls()


def recommend_backend(cuda_available: bool) -> str:
    """Pick the best backend for the current hardware.

    - On GPU: ``wav2vec2`` (significantly more accurate for English).
    - On CPU: ``allosaurus`` (lightweight, decent quality).
    """
    return "wav2vec2" if cuda_available else "allosaurus"


def list_backends() -> list[dict]:
    out = []
    for name, cls in _REGISTRY.items():
        try:
            backend = build_backend(name)
            available = backend.is_available()
        except Exception:
            available = False
        out.append({"name": name, "available": available})
    return out
