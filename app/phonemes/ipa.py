"""Phoneme utilities: ARPAbet <-> IPA, stress handling, normalization."""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable


_ARPABET_TO_IPA: dict[str, str] = {
    # Vowels
    "AA": "ɑ",
    "AE": "æ",
    "AH": "ʌ",
    "AH0": "ə",
    "AO": "ɔ",
    "AO0": "ə",
    "AW": "aʊ",
    "AY": "aɪ",
    "EH": "ɛ",
    "ER": "ɝ",
    "ER0": "ɚ",
    "EY": "eɪ",
    "IH": "ɪ",
    "IH0": "ɨ",
    "IY": "i",
    "IY0": "ɨ",
    "OW": "oʊ",
    "OY": "ɔɪ",
    "UH": "ʊ",
    "UW": "u",
    "UX": "u",
    # Consonants
    "B": "b",
    "CH": "tʃ",
    "D": "d",
    "DH": "ð",
    "F": "f",
    "G": "ɡ",
    "HH": "h",
    "JH": "dʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "P": "p",
    "R": "ɹ",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}

_VOWELS_WITH_STRESS = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER",
    "EY", "IH", "IY", "OW", "OY", "UH", "UW",
}

_STRESS_MARK = {"0": "", "1": "ˈ", "2": "ˌ"}


def _strip_stress(phon: str) -> str:
    if not phon:
        return phon
    if phon[-1] in "012":
        return phon[:-1]
    return phon


def arpabet_to_ipa(arpabet: Iterable[str], keep_stress: bool = True) -> str:
    """Convert a list of ARPAbet phonemes (with stress digits) to an IPA string.

    Lookup order for each token:
    1. Exact token with stress digit (e.g. ``AH0``) so that schwa stays schwa
       instead of falling back to the stressed ``ʌ``.
    2. Bare phoneme (e.g. ``AH``) when no digit is present.
    """
    out: list[str] = []
    pending_stress: str = ""
    for raw in arpabet:
        token = raw.strip().upper()
        if not token:
            continue
        stress = ""
        if token[-1] in "012":
            stress = token[-1]
            base = token[:-1]
        else:
            base = token

        ipa = _ARPABET_TO_IPA.get(token) or _ARPABET_TO_IPA.get(base)
        if ipa is None:
            continue
        if keep_stress and stress and base in _VOWELS_WITH_STRESS:
            pending_stress = _STRESS_MARK.get(stress, "")
        if pending_stress and ipa[0] in "ɑæʌɔɛɝɚɪɨieɨoʊʊu":
            ipa = pending_stress + ipa
            pending_stress = ""
        out.append(ipa)
    return "".join(out)


def normalize_word(w: str) -> str:
    w = unicodedata.normalize("NFKD", w)
    w = w.encode("ascii", "ignore").decode("ascii")
    w = w.lower().strip()
    w = re.sub(r"[^a-z'\- ]+", " ", w)
    w = re.sub(r"\s+", " ", w)
    return w.strip()


def split_phonemes(arpabet: Iterable[str]) -> list[str]:
    """Split a list of ARPAbet tokens (with possible stress digits) into clean phonemes."""
    result: list[str] = []
    for raw in arpabet:
        phon = raw.strip().upper()
        if not phon:
            continue
        if phon[-1] in "012":
            phon = phon[:-1]
        if phon in _ARPABET_TO_IPA:
            result.append(phon)
    return result


def ipa_to_phoneme_list(ipa: str) -> list[str]:
    """Split an IPA string into a list of phoneme symbols (best-effort).

    Handles common multi-character IPA symbols used by Allosaurus and espeak-ng.
    """
    if not ipa:
        return []
    # Ordered multi-char patterns (longest first)
    multi = sorted(
        {
            "tʃ", "dʒ", "aɪ", "aʊ", "eɪ", "oʊ", "ɔɪ",
            "ə", "ɝ", "ɚ", "ɪ", "ʊ", "ɛ", "æ", "ʌ", "ɑ", "ɔ", "ɨ",
            "θ", "ð", "ʃ", "ʒ", "ŋ", "ɡ", "ɹ", "j", "w", "h",
        },
        key=len,
        reverse=True,
    )
    cleaned = re.sub(r"[ˈˌ.ː\s]+", "", ipa)
    out: list[str] = []
    i = 0
    while i < len(cleaned):
        matched = False
        for m in multi:
            if cleaned.startswith(m, i):
                out.append(m)
                i += len(m)
                matched = True
                break
        if not matched:
            out.append(cleaned[i])
            i += 1
    return out
