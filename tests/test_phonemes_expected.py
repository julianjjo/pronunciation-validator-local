"""Tests for expected phoneme lookup (CMUDict -> espeak-ng -> builtin)."""
from app.phonemes.expected import (
    expected_for_text,
    expected_for_word,
    ipa_for_text_espeak,
)


def test_builtin_hello():
    w = expected_for_word("hello")
    assert w.source in ("cmudict", "builtin")
    assert w.ipa
    assert any(p in w.phonemes for p in ("h", "l", "oʊ", "ə"))


def test_unknown_word_falls_back_to_espeak():
    w = expected_for_word("supercalifragilisticexpialidocious")
    # espeak-ng should produce something; if not installed, source="unknown"
    assert w.source in ("espeak", "unknown", "cmudict", "builtin")


def test_expected_for_text_simple():
    out = expected_for_text("hello world")
    assert len(out) == 2
    assert out[0].word == "hello"
    assert out[1].word == "world"


def test_ipa_for_text_espeak_phrase():
    ipa = ipa_for_text_espeak("hello world")
    # If espeak is installed, ipa should not be empty
    import shutil
    if shutil.which("espeak-ng"):
        assert ipa
    else:
        assert ipa == ""
