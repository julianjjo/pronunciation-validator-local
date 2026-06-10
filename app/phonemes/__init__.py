"""Phoneme subpackage: ARPAbet/IPA conversions and expected-phoneme lookup."""
from .ipa import (  # noqa: F401
    arpabet_to_ipa,
    ipa_to_phoneme_list,
    normalize_word,
    split_phonemes,
)
