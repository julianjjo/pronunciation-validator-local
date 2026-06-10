"""Tests for ARPAbet <-> IPA conversion and phoneme splitting."""
from app.phonemes.ipa import (
    arpabet_to_ipa,
    ipa_to_phoneme_list,
    normalize_word,
    split_phonemes,
)


def test_arpabet_to_ipa_hello():
    out = arpabet_to_ipa(["HH", "AH0", "L", "OW1"], keep_stress=True)
    assert "h" in out
    assert "l" in out
    assert "ˈo" in out
    assert "ə" in out


def test_arpabet_to_ipa_no_stress():
    out = arpabet_to_ipa(["HH", "AH0", "L", "OW1"], keep_stress=False)
    assert "ˈ" not in out
    assert "ˌ" not in out


def test_split_phonemes_strips_stress():
    out = split_phonemes(["HH", "AH0", "OW1", "NOPE"])
    assert "HH" in out
    assert "AH" in out
    assert "OW" in out
    assert "NOPE" not in out


def test_ipa_to_phoneme_list_handles_multi_char():
    out = ipa_to_phoneme_list("həˈloʊ")
    assert "h" in out
    assert "ə" in out
    assert "l" in out
    assert "oʊ" in out


def test_ipa_to_phoneme_list_diphthongs():
    out = ipa_to_phoneme_list("aɪeɪoʊɔɪ")
    assert "aɪ" in out
    assert "eɪ" in out
    assert "oʊ" in out
    assert "ɔɪ" in out


def test_normalize_word_basic():
    assert normalize_word("Hello,") == "hello"
    assert normalize_word("don't") == "don't"
    assert normalize_word("  HELLO  ") == "hello"
