"""Expected phoneme lookup: CMUDict (ARPAbet) + espeak-ng fallback (IPA)."""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

from .ipa import arpabet_to_ipa, ipa_to_phoneme_list, normalize_word

LOGGER = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_CMUDICT_CANDIDATES = [
    _DATA_DIR / "cmudict.dict",
    _DATA_DIR / "cmudict-0.7b",
    Path("/usr/share/dict/cmudict"),
    Path("/usr/share/cmudict/cmudict-0.7b"),
]

# Built-in minimal fallback for the most common English words (ARPAbet, stress-marked).
# Used only if neither CMUDict file nor espeak-ng is available.
_BUILTIN_ARPABET: dict[str, list[str]] = {
    "i": ["AY1"],
    "you": ["Y UW1"],
    "the": ["DH AH0"],
    "a": ["AH0"],
    "an": ["AE1 N"],
    "and": ["AE1 N D"],
    "or": ["AO1 R"],
    "but": ["B AH1 T"],
    "is": ["IH1 Z"],
    "are": ["AA1 R"],
    "was": ["W AA1 Z"],
    "were": ["W ER1"],
    "be": ["B IY1"],
    "been": ["B IH1 N"],
    "have": ["HH AE1 V"],
    "has": ["HH AE1 Z"],
    "had": ["HH AE1 D"],
    "do": ["D UW1"],
    "does": ["D AH1 Z"],
    "did": ["D IH1 D"],
    "will": ["W IH1 L"],
    "would": ["W UH1 D"],
    "can": ["K AE1 N"],
    "could": ["K UH1 D"],
    "should": ["SH UH1 D"],
    "may": ["M EY1"],
    "might": ["M AY1 T"],
    "must": ["M AH1 S T"],
    "i": ["AY1"],
    "me": ["M IY1"],
    "my": ["M AY1"],
    "we": ["W IY1"],
    "us": ["AH1 S"],
    "our": ["AW1 ER0"],
    "you": ["Y UW1"],
    "your": ["Y AO1 R"],
    "he": ["HH IY1"],
    "him": ["HH IH1 M"],
    "his": ["HH IH1 Z"],
    "she": ["SH IY1"],
    "her": ["HH ER1"],
    "it": ["IH1 T"],
    "its": ["IH1 T S"],
    "they": ["DH EY1"],
    "them": ["DH EH1 M"],
    "their": ["DH EH1 R"],
    "this": ["DH IH1 S"],
    "that": ["DH AE1 T"],
    "these": ["DH IY1 Z"],
    "those": ["DH OW1 Z"],
    "hello": ["HH AH0 L OW1"],
    "hi": ["HH AY1"],
    "good": ["G UH1 D"],
    "morning": ["M AO1 R N IH0 NG"],
    "evening": ["IY1 V N IH0 NG"],
    "night": ["N AY1 T"],
    "day": ["D EY1"],
    "yes": ["Y EH1 S"],
    "no": ["N OW1"],
    "ok": ["OW1 K EY1"],
    "okay": ["OW0 K EY1"],
    "please": ["P L IY1 Z"],
    "thanks": ["TH AE1 NG K S"],
    "thank": ["TH AE1 NG K"],
    "sells": ["S EH1 L Z"],
    "sell": ["S EH1 L"],
    "sea": ["S IY1"],
    "seashells": ["S IY1 SH EH1 L Z"],
    "shell": ["SH EH1 L"],
    "shells": ["SH EH1 L Z"],
    "she": ["SH IY1"],
    "world": ["W ER1 L D"],
    "house": ["HH AW1 S"],
    "home": ["HH OW1 M"],
    "love": ["L AH1 V"],
    "like": ["L AY1 K"],
    "want": ["W AA1 N T"],
    "need": ["N IY1 D"],
    "go": ["G OW1"],
    "come": ["K AH1 M"],
    "see": ["S IY1"],
    "look": ["L UH1 K"],
    "listen": ["L IH1 S AH0 N"],
    "speak": ["S P IY1 K"],
    "say": ["S EY1"],
    "tell": ["T EH1 L"],
    "read": ["R IY1 D"],
    "write": ["R AY1 T"],
    "work": ["W ER1 K"],
    "make": ["M EY1 K"],
    "do": ["D UW1"],
    "have": ["HH AE1 V"],
    "take": ["T EY1 K"],
    "give": ["G IH1 V"],
    "know": ["N OW1"],
    "think": ["TH IH1 NG K"],
    "feel": ["F IY1 L"],
    "good": ["G UH1 D"],
    "bad": ["B AE1 D"],
    "big": ["B IH1 G"],
    "small": ["S M AO1 L"],
    "great": ["G R EY1 T"],
    "nice": ["N AY1 S"],
    "fine": ["F AY1 N"],
    "happy": ["HH AE1 P IY0"],
    "sad": ["S AE1 D"],
    "tired": ["T AY1 ER0 D"],
    "busy": ["B IH1 Z IY0"],
    "ready": ["R EH1 D IY0"],
    "one": ["W AH1 N"],
    "two": ["T UW1"],
    "three": ["TH R IY1"],
    "four": ["F AO1 R"],
    "five": ["F AY1 V"],
    "six": ["S IH1 K S"],
    "seven": ["S EH1 V AH0 N"],
    "eight": ["EY1 T"],
    "nine": ["N AY1 N"],
    "ten": ["T EH1 N"],
}


@dataclass(frozen=True)
class ExpectedWord:
    word: str
    source: str  # "cmudict" | "espeak" | "builtin"
    arpabet: Optional[tuple[str, ...]]
    ipa: str
    phonemes: tuple[str, ...]


def _find_cmudict_file() -> Optional[Path]:
    for cand in _CMUDICT_CANDIDATES:
        if cand.exists() and cand.is_file():
            return cand
    return None


@lru_cache(maxsize=1)
def _load_cmudict() -> dict[str, list[tuple[str, ...]]]:
    """Return a mapping word -> list of ARPAbet pronunciations (stress-marked tokens)."""
    path = _find_cmudict_file()
    if path is None:
        try:
            import cmudict  # type: ignore

            raw = cmudict.dict()
            return {
                normalize_word(w): [tuple(p) for p in raw[w]]
                for w in raw
                if normalize_word(w)
            }
        except Exception:
            return {}
    out: dict[str, list[tuple[str, ...]]] = {}
    with path.open("r", encoding="latin-1") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith(";;;") or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            word_raw = parts[0]
            word = normalize_word(word_raw.rstrip("0123456789").lower())
            phonemes = tuple(parts[1:])
            out.setdefault(word, []).append(phonemes)
    return out


def _espeak_ipa(word: str, voice: str = "en-us", bin_path: str = "espeak-ng") -> Optional[str]:
    if not shutil.which(bin_path):
        return None
    try:
        result = subprocess.run(
            [bin_path, "-q", "--ipa=3", "-v", voice, word],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return result.stdout.strip().splitlines()[-1].strip()
    except Exception as exc:
        LOGGER.debug("espeak-ng failed for %r: %s", word, exc)
        return None


def _lookup_arpabet(word: str) -> Optional[tuple[tuple[str, ...], str]]:
    norm = normalize_word(word)
    if not norm:
        return None
    cmudict = _load_cmudict()
    if norm in cmudict and cmudict[norm]:
        return tuple(cmudict[norm][0]), "cmudict"
    if norm in _BUILTIN_ARPABET:
        # Stored as ``[<space-separated ARPAbet string>]``; flatten and split.
        value = _BUILTIN_ARPABET[norm]
        flat = " ".join(value) if isinstance(value, list) else value
        return tuple(flat.split()), "builtin"
    return None


def expected_for_word(word: str, voice: str = "en-us", bin_path: str = "espeak-ng") -> ExpectedWord:
    """Return the expected phoneme sequence for a single word.

    Tries CMUDict -> espeak-ng -> built-in minimal dict.
    """
    norm = normalize_word(word)
    found = _lookup_arpabet(norm)
    if found is not None:
        arpabet, source = found
        ipa = arpabet_to_ipa(arpabet, keep_stress=True)
        return ExpectedWord(
            word=norm or word,
            source=source,
            arpabet=arpabet,
            ipa=ipa,
            phonemes=tuple(ipa_to_phoneme_list(ipa)),
        )
    ipa = _espeak_ipa(word, voice=voice, bin_path=bin_path) or ""
    if ipa:
        return ExpectedWord(
            word=norm or word,
            source="espeak",
            arpabet=None,
            ipa=ipa,
            phonemes=tuple(ipa_to_phoneme_list(ipa)),
        )
    return ExpectedWord(
        word=norm or word,
        source="unknown",
        arpabet=None,
        ipa="",
        phonemes=(),
    )


def expected_for_text(text: str, voice: str = "en-us", bin_path: str = "espeak-ng") -> list[ExpectedWord]:
    """Return a list of ExpectedWord for each whitespace-delimited token in the text."""
    tokens = [t for t in (text or "").split() if t]
    return [expected_for_token(t, voice=voice, bin_path=bin_path) for t in tokens]


def expected_for_token(token: str, voice: str = "en-us", bin_path: str = "espeak-ng") -> ExpectedWord:
    """Strip non-word punctuation from a token and look it up."""
    cleaned = "".join(ch for ch in token if ch.isalpha() or ch in "'-")
    return expected_for_word(cleaned or token, voice=voice, bin_path=bin_path)


def ipa_for_text_espeak(text: str, voice: str = "en-us", bin_path: str = "espeak-ng") -> str:
    """Generate a single IPA string for a whole phrase using espeak-ng (for display)."""
    if not shutil.which(bin_path):
        return ""
    try:
        result = subprocess.run(
            [bin_path, "-q", "--ipa=3", "-v", voice, text],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return result.stdout.strip().splitlines()[-1].strip()
    except Exception as exc:
        LOGGER.debug("espeak-ng phrase ipa failed: %s", exc)
        return ""


def ensure_cmudict_or_default() -> dict[str, list[tuple[str, ...]]]:
    """Force-load the dictionary and return it (or empty dict if none available)."""
    return _load_cmudict()


def data_dir() -> Path:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    return _DATA_DIR
