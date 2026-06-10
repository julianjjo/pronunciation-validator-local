"""Tests for the Allosaurus backend (v1.0.x API).

We mock the underlying ``allosaurus`` package since it isn't installed in CI
and requires a 250MB model download. The test verifies our backend uses the
correct ``lang_id`` keyword and only accepts .wav inputs.
"""
from pathlib import Path
from unittest import mock

import pytest


def test_allosaurus_backend_calls_recognize_with_lang_id(tmp_path: Path):
    from app.backends import allosaurus_b

    wav = tmp_path / "fake.wav"
    wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

    fake_model = mock.MagicMock()
    fake_model.recognize.return_value = iter(["h", "ə", "l", "oʊ"])

    fake_info = mock.Mock()
    fake_info.frames = 16000
    fake_info.samplerate = 16000

    with mock.patch.object(allosaurus_b, "_load_model", return_value=fake_model), \
         mock.patch("soundfile.info", return_value=fake_info):
        backend = allosaurus_b.AllosaurusBackend()
        result = backend.recognize(wav)

    assert result.error is None
    assert result.raw_ipa == "həloʊ"
    assert result.phoneme_sequence == ["h", "ə", "l", "oʊ"]
    fake_model.recognize.assert_called_once()
    call_kwargs = fake_model.recognize.call_args.kwargs
    assert "lang_id" in call_kwargs
    assert "lang" not in call_kwargs
    # English-specific inventory by default (cleaner output than 'ipa')
    assert call_kwargs["lang_id"] == "eng"
    assert "inference" not in call_kwargs
    # Per Allosaurus docs, 1.0 is the default and emits the most phones
    assert call_kwargs["emit"] == 1.0


def test_allosaurus_backend_rejects_non_wav(tmp_path: Path):
    """Non-WAV files (e.g. MP3) must be rejected with a clear error."""
    from app.backends import allosaurus_b

    fake_model = mock.MagicMock()
    fake_file = tmp_path / "song.mp3"
    fake_file.write_bytes(b"\x00\x00\x00\x00")

    with mock.patch.object(allosaurus_b, "_load_model", return_value=fake_model):
        backend = allosaurus_b.AllosaurusBackend()
        result = backend.recognize(fake_file)

    assert result.error is not None
    assert ".wav" in result.error or "wav" in result.error.lower()
    fake_model.recognize.assert_not_called()


def test_allosaurus_backend_reports_install_error_when_model_missing(tmp_path: Path):
    from app.backends import allosaurus_b

    wav = tmp_path / "x.wav"
    wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

    with mock.patch.object(allosaurus_b, "_load_model", return_value=None):
        backend = allosaurus_b.AllosaurusBackend(model_name="eng2102")
        result = backend.recognize(wav)
    assert result.error is not None
    # Error must mention the eng2102 model name and tell the user how to download it
    msg = result.error.lower()
    assert "eng2102" in msg
    assert "download" in msg or "download_model" in msg
    assert "allosaurus" in msg
