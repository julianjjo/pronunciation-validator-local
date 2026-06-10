"""Abstract interface for phoneme recognition backends."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class PhonemeResult:
    """A recognized phoneme segment with timing and confidence."""

    phoneme: str
    start: float
    end: float
    confidence: float = 1.0


@dataclass
class RecognitionResult:
    """Result of running a phoneme backend on an audio file."""

    backend: str
    phonemes: list[PhonemeResult] = field(default_factory=list)
    raw_ipa: str = ""
    sample_rate: int = 16000
    duration: float = 0.0
    error: Optional[str] = None

    @property
    def phoneme_sequence(self) -> list[str]:
        return [p.phoneme for p in self.phonemes]

    @property
    def phoneme_string(self) -> str:
        return "".join(self.phoneme_sequence)


class PhonemeBackend(ABC):
    name: str = "base"

    @abstractmethod
    def recognize(self, audio_path: Path) -> RecognitionResult:
        """Run phoneme recognition on the given audio file."""
        raise NotImplementedError

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the backend can run in the current environment."""
        raise NotImplementedError

    def warmup(self) -> None:
        """Optional warmup; default no-op."""
        return None
