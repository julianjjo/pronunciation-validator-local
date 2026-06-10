"""Tests for the Audio preprocessing module (uses numpy + soundfile only)."""
from pathlib import Path

import numpy as np
import soundfile as sf

from app.preprocess import convert_to_wav_16k, denoise, load_audio_16k_mono, trim_silence


def test_load_and_resample(tmp_path: Path):
    sr = 44100
    t = np.linspace(0, 1.0, int(sr * 1.0), endpoint=False)
    data = 0.3 * np.sin(2 * np.pi * 440 * t).astype("float32")
    p = tmp_path / "tone.wav"
    sf.write(str(p), data, sr)
    out = load_audio_16k_mono(p)
    assert out.dtype == np.float32
    assert out.ndim == 1
    assert abs(len(out) - 16000) < 200  # within a small tolerance


def test_trim_silence_removes_padding(tmp_path: Path):
    sr = 16000
    pad = np.zeros(8000, dtype="float32")
    t = np.linspace(0, 0.5, 8000, endpoint=False)
    tone = 0.5 * np.sin(2 * np.pi * 440 * t).astype("float32")
    out = trim_silence(np.concatenate([pad, tone, pad]), sr=sr)
    assert len(out) < 24000  # significantly less than original 24k


def test_denoise_returns_same_shape():
    x = np.random.RandomState(0).normal(0, 0.01, 16000).astype("float32")
    y = denoise(x, sr=16000)
    assert y.shape == x.shape


def test_convert_to_wav_16k_from_webm(tmp_path: Path):
    """WebM/Opus (browser MediaRecorder output) must convert to 16kHz mono WAV."""
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        import pytest
        pytest.skip("ffmpeg not installed")

    sr = 16000
    t = np.linspace(0, 1.0, int(sr * 1.0), endpoint=False)
    audio = 0.3 * np.sin(2 * np.pi * 440 * t).astype("float32")
    src_wav = tmp_path / "src.wav"
    sf.write(str(src_wav), audio, sr)

    webm = tmp_path / "rec.webm"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(src_wav),
            "-c:a", "libopus", "-b:a", "64k",
            str(webm),
        ],
        check=True,
    )
    assert webm.stat().st_size > 0

    dst = tmp_path / "out.wav"
    result = convert_to_wav_16k(webm, dst)
    assert result == dst
    assert dst.exists()
    assert dst.stat().st_size > 44  # more than just a WAV header

    data, out_sr = sf.read(str(dst))
    assert out_sr == 16000
    assert data.ndim == 1
    assert data.size > 0
