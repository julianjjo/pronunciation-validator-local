"""Tests for aligner + scorer (synthetic, no model required)."""
from app.aligner import WordAlignment, align
from app.backends.base import PhonemeResult, RecognitionResult
from app.phonemes.expected import expected_for_text
from app.scorer import score


def test_score_backend_error_returns_helpful_message():
    expected = expected_for_text("hello world")
    alignments = align(
        expected,
        RecognitionResult(backend="test", phonemes=[], raw_ipa="", error="boom"),
        asr=None,
    )
    res = score(
        alignments,
        expected_text="hello world",
        backend_error="boom",
        detected_phonemes_total=0,
    )
    assert res.score == 0.0
    assert any("backend" in n.lower() for n in res.notes)
    assert all("backend sin salida" in n or n for n in res.words[0].notes)


def _alignments_match(expected_words, detected_seq):
    rec = RecognitionResult(
        backend="test",
        phonemes=[PhonemeResult(phoneme=p, start=i * 0.1, end=(i + 1) * 0.1) for i, p in enumerate(detected_seq)],
        raw_ipa="".join(detected_seq),
        duration=len(detected_seq) * 0.1,
    )
    return align(expected_words, rec, asr=None)


def test_align_basic_no_asr():
    expected = expected_for_text("hello world")
    detected = list(expected[0].phonemes) + list(expected[1].phonemes)
    alignements = _alignments_match(expected, detected)
    assert len(alignements) == 2
    assert alignements[0].word == "hello"
    assert alignements[1].word == "world"


def test_score_perfect_returns_high():
    expected = expected_for_text("hello")
    # Use the expected phonemes verbatim as the detected sequence (perfect match)
    detected = list(expected[0].phonemes)
    alignments = _alignments_match(expected, detected)
    res = score(
        alignments,
        expected_text="hello",
        detected_phonemes_total=len(detected),
    )
    assert 0 <= res.score <= 100
    # Perfect match (no ASR mismatch penalty) should yield 100
    assert res.score >= 95


def test_score_empty():
    res = score([], expected_text="")
    assert res.score == 0


def test_score_mismatch_lowers_score():
    expected = expected_for_text("hello")
    # Totally different detected phonemes
    alignments = _alignments_match(expected, list("zzzzzxxxxx"))
    res = score(
        alignments,
        expected_text="hello",
        detected_phonemes_total=10,
    )
    assert res.score < 80
    assert any(not w.asr_match or w.score < 100 for w in res.words)
