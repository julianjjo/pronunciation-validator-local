"""Score 0-100 with per-word breakdown and suggestions."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from .aligner import WordAlignment


@dataclass
class WordScore:
    word: str
    score: float
    asr_match: bool
    asr_probability: float
    similarity: float
    notes: list[str] = field(default_factory=list)
    expected_ipa: str = ""
    detected_ipa: str = ""


@dataclass
class ScoreResult:
    score: float
    words: list[WordScore] = field(default_factory=list)
    expected_text: str = ""
    detected_text: str = ""
    notes: list[str] = field(default_factory=list)


def _phoneme_edit_distance(a: Iterable[str], b: Iterable[str]) -> int:
    a_list = list(a)
    b_list = list(b)
    if not a_list:
        return len(b_list)
    if not b_list:
        return len(a_list)
    prev = list(range(len(b_list) + 1))
    for i, av in enumerate(a_list, start=1):
        cur = [i] + [0] * len(b_list)
        for j, bv in enumerate(b_list, start=1):
            ins = cur[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (0 if av == bv else 1)
            cur[j] = min(ins, dele, sub)
        prev = cur
    return prev[-1]


def _build_notes(al: WordAlignment) -> list[str]:
    notes: list[str] = []
    if not al.asr_match:
        if al.detected_phonemes and not al.expected_phonemes:
            notes.append("palabra no reconocida como pronunciada")
        elif al.expected_phonemes and not al.detected_phonemes:
            notes.append("no se detectaron fonemas para esta palabra")
        else:
            notes.append("palabra dicha con baja fidelidad")
    if al.similarity < 0.5 and al.expected_phonemes:
        notes.append("diferencia fonética notable: revisa vocales y consonantes clave")
    deletes = [op[1] for op in al.ops if op[0] == "delete"]
    if deletes:
        notes.append(f"omitiste: {', '.join(deletes)}")
    inserts = [op[1] for op in al.ops if op[0] == "insert"]
    if inserts:
        notes.append(f"añadiste: {', '.join(inserts)}")
    replaces = [op[1] for op in al.ops if op[0] == "replace"]
    if replaces:
        notes.append(f"sustituciones: {', '.join(replaces)}")
    if al.asr_match and al.similarity < 0.7:
        notes.append("palabra correcta pero con acento o fonemas distintos")
    return notes


def score(
    alignments: list[WordAlignment],
    expected_text: str,
    detected_text: str = "",
    *,
    backend_error: Optional[str] = None,
    detected_phonemes_total: int = 0,
) -> ScoreResult:
    if not alignments:
        return ScoreResult(
            score=0.0,
            words=[],
            expected_text=expected_text,
            detected_text=detected_text,
            notes=["no hay alineamientos para puntuar"],
        )

    # If the backend failed, surface the error and skip phoneme scoring.
    if backend_error or detected_phonemes_total == 0:
        notes = ["backend no produjo fonemas; no se puede puntuar la pronunciación"]
        if backend_error:
            notes.append(f"backend error: {backend_error}")
        for al in alignments:
            ws = WordScore(
                word=al.word,
                score=0.0,
                asr_match=al.asr_match,
                asr_probability=al.asr_probability,
                similarity=0.0,
                notes=["backend sin salida — reintenta o cambia de backend"],
                expected_ipa=al.expected_ipa,
                detected_ipa="",
            )
            word_scores: list[WordScore] = [ws]  # type: ignore[assignment]
        return ScoreResult(
            score=0.0,
            words=word_scores,
            expected_text=expected_text,
            detected_text=detected_text,
            notes=notes,
        )

    word_scores = []
    correct = 0
    asr_provided = any(al.asr_probability > 0 for al in alignments) or detected_text
    phoneme_total = 0
    phoneme_edits = 0
    for al in alignments:
        if al.asr_match:
            correct += 1
        ed = _phoneme_edit_distance(al.expected_phonemes, al.detected_phonemes)
        denom = max(len(al.expected_phonemes), len(al.detected_phonemes), 1)
        phoneme_total += denom
        phoneme_edits += ed
        # Base per-word score from phoneme edit distance
        ws_score = 100.0 * (1 - ed / denom)
        # ASR-based confidence modifier (only when ASR was actually used)
        if asr_provided and not al.asr_match:
            ws_score *= 0.4  # heavy penalty for wrong word
        ws_score = max(0.0, min(100.0, ws_score))
        word_scores.append(
            WordScore(
                word=al.word,
                score=round(ws_score, 1),
                asr_match=al.asr_match,
                asr_probability=al.asr_probability,
                similarity=al.similarity,
                notes=_build_notes(al),
                expected_ipa=al.expected_ipa,
                detected_ipa=al.detected_ipa,
            )
        )

    # Global score: mean of per-word scores. Per-word scores already factor in
    # both phoneme edit distance and ASR match, so this preserves the per-word
    # ASR penalty we already applied.
    score_val = round(sum(w.score for w in word_scores) / len(word_scores), 1)
    _ = correct  # kept for future per-phrase metrics

    notes: list[str] = []
    if score_val >= 90:
        notes.append("excelente pronunciación")
    elif score_val >= 75:
        notes.append("buena pronunciación, pequeños detalles a pulir")
    elif score_val >= 50:
        notes.append("pronunciación entendible, practica las palabras con menor score")
    else:
        notes.append("revisa la guía fonética y vuelve a intentar")

    return ScoreResult(
        score=score_val,
        words=word_scores,
        expected_text=expected_text,
        detected_text=detected_text,
        notes=notes,
    )
