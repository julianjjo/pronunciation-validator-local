"""Align detected phoneme stream to expected per-word phoneme sequences."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from .asr import ASRResult, WordToken
from .backends.base import PhonemeResult, RecognitionResult
from .phonemes.expected import ExpectedWord
from .phonemes.ipa import ipa_to_phoneme_list


@dataclass
class WordAlignment:
    word: str
    expected_phonemes: list[str] = field(default_factory=list)
    detected_phonemes: list[str] = field(default_factory=list)
    expected_ipa: str = ""
    detected_ipa: str = ""
    asr_match: bool = False
    asr_probability: float = 0.0
    start: float = 0.0
    end: float = 0.0
    source: str = "unknown"  # "cmudict" | "espeak" | "builtin" | "unknown"
    ops: list[tuple[str, str]] = field(default_factory=list)  # diff ops
    similarity: float = 0.0


def _diff(a: Iterable[str], b: Iterable[str]) -> list[tuple[str, str]]:
    """Return op tuples using difflib: ('equal'|'replace'|'insert'|'delete', a_token|b_token)."""
    import difflib

    a_list = list(a)
    b_list = list(b)
    sm = difflib.SequenceMatcher(a=a_list, b=b_list, autojunk=False)
    out: list[tuple[str, str]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                out.append(("equal", a_list[i1 + k]))
        elif tag == "replace":
            ax = a_list[i1:i2]
            bx = b_list[j1:j2]
            n = min(len(ax), len(bx))
            for k in range(n):
                out.append(("replace", f"{ax[k]}->{bx[k]}"))
            for k in range(n, len(ax)):
                out.append(("delete", ax[k]))
            for k in range(n, len(bx)):
                out.append(("insert", bx[k]))
        elif tag == "delete":
            for k in range(i1, i2):
                out.append(("delete", a_list[k]))
        elif tag == "insert":
            for k in range(j1, j2):
                out.append(("insert", b_list[k]))
    return out


def _pick_window(phs: list[PhonemeResult], start: float, end: float) -> list[PhonemeResult]:
    if not phs:
        return []
    if end <= start:
        return list(phs)
    if end - start < 0.05:
        center = (start + end) / 2
        return [p for p in phs if abs((p.start + p.end) / 2 - center) < 0.2]
    return [p for p in phs if p.end > start and p.start < end]


def _text_norm(s: str) -> str:
    import re

    s = s.lower().strip()
    s = re.sub(r"[^a-z'\- ]+", "", s)
    return s.strip()


def align(
    expected: list[ExpectedWord],
    recognition: RecognitionResult,
    asr: Optional[ASRResult] = None,
) -> list[WordAlignment]:
    """Align each expected word to the detected phonemes using ASR timestamps if available."""
    if not expected:
        return []

    out: list[WordAlignment] = []
    detected_total = recognition.phoneme_sequence

    if asr is not None and asr.words:
        # Build map word_text -> WordToken
        asr_words: list[WordToken] = [w for w in asr.words if w.text]
        n = len(expected)
        m = len(asr_words)
        import difflib

        expected_texts = [_text_norm(e.word) for e in expected]
        asr_texts = [_text_norm(w.text) for w in asr_words]
        sm = difflib.SequenceMatcher(a=expected_texts, b=asr_texts, autojunk=False)
        matched_pairs: list[tuple[int, int]] = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(min(i2 - i1, j2 - j1)):
                    matched_pairs.append((i1 + k, j1 + k))
            elif tag == "replace":
                n_r = min(i2 - i1, j2 - j1)
                for k in range(n_r):
                    matched_pairs.append((i1 + k, j1 + k))
        # Build per-word start/end from ASR, falling back to even split
        per_word: list[tuple[float, float, float]] = []
        cursor = 0.0
        if asr.words:
            total_dur = max((w.end for w in asr.words), default=0.0)
        else:
            total_dur = recognition.duration
        for idx, exp in enumerate(expected):
            match = next((p[1] for p in matched_pairs if p[0] == idx), None)
            if match is not None and match < len(asr.words):
                w = asr.words[match]
                per_word.append((w.start, w.end, w.probability))
                asr_match = _text_norm(exp.word) == _text_norm(w.text)
            else:
                # Even split
                per_word.append((cursor, cursor + 0.1, 0.0))
                asr_match = False
            cursor += 0.1
        for idx, exp in enumerate(expected):
            start, end, prob = per_word[idx]
            window = _pick_window(recognition.phonemes, start, end)
            detected_phonemes = ipa_to_phoneme_list("".join(p.phoneme for p in window))
            expected_phonemes = list(exp.phonemes)
            ops = _diff(expected_phonemes, detected_phonemes)
            match = next((p[1] for p in matched_pairs if p[0] == idx), None)
            asr_match = False
            if match is not None and match < len(asr.words):
                asr_match = _text_norm(exp.word) == _text_norm(asr.words[match].text)
                prob = asr.words[match].probability
            similarity = _phoneme_similarity(expected_phonemes, detected_phonemes)
            out.append(
                WordAlignment(
                    word=exp.word,
                    expected_phonemes=expected_phonemes,
                    detected_phonemes=detected_phonemes,
                    expected_ipa=exp.ipa,
                    detected_ipa="".join(detected_phonemes),
                    asr_match=asr_match,
                    asr_probability=float(prob),
                    start=start,
                    end=end,
                    source=exp.source,
                    ops=ops,
                    similarity=similarity,
                )
            )
        return out

    # No ASR info: split detected stream evenly across expected words
    n = len(expected)
    chunk_size = max(1, len(detected_total) // n) if detected_total else 0
    for idx, exp in enumerate(expected):
        start = idx * chunk_size
        end = (idx + 1) * chunk_size if idx < n - 1 else len(detected_total)
        detected_phonemes = detected_total[start:end]
        ops = _diff(exp.phonemes, detected_phonemes)
        similarity = _phoneme_similarity(exp.phonemes, detected_phonemes)
        out.append(
            WordAlignment(
                word=exp.word,
                expected_phonemes=list(exp.phonemes),
                detected_phonemes=detected_phonemes,
                expected_ipa=exp.ipa,
                detected_ipa="".join(detected_phonemes),
                asr_match=False,
                asr_probability=0.0,
                start=0.0,
                end=0.0,
                source=exp.source,
                ops=ops,
                similarity=similarity,
            )
        )
    return out


def _phoneme_similarity(a: list[str], b: list[str]) -> float:
    import difflib

    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(a=a, b=b, autojunk=False).ratio()
