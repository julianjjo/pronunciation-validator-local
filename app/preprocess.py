"""Audio preprocessing: mono conversion, resample to 16kHz, denoise, VAD-trim."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import soundfile as sf

LOGGER = logging.getLogger(__name__)


def load_audio_16k_mono(path: Path) -> np.ndarray:
    """Load an audio file, convert to mono, resample to 16kHz float32."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception as exc:
        raise RuntimeError(f"unable to read audio: {exc}")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        try:
            from scipy.signal import resample_poly

            from math import gcd

            g = gcd(sr, 16000)
            data = resample_poly(data, 16000 // g, sr // g).astype("float32")
        except Exception:
            length = int(len(data) * 16000 / sr)
            data = np.array(
                [float(data[int(i * len(data) / length)]) for i in range(length)],
                dtype="float32",
            )
    return data


def trim_silence(
    data: np.ndarray,
    sr: int = 16000,
    frame_ms: int = 30,
    aggressiveness: int = 1,
    pad_ms: int = 300,
    min_keep_ms: int = 300,
) -> np.ndarray:
    """Trim leading/trailing silence using webrtcvad if available; fallback to RMS.

    Parameters
    ----------
    aggressiveness
        0..3, where 0 is most permissive. Default 1 (webrtcvad default) keeps
        the speech of soft-spoken learners; 2+ tends to clip the tail of
        words when using a laptop microphone.
    pad_ms
        Milliseconds of padding kept on each side of the voiced region. 0
        means an exact cut, which produces an abrupt waveform and confuses
        acoustic models.
    min_keep_ms
        If the resulting audio is shorter than this, return the original
        untouched — it's safer to keep a little silence than to feed the
        acoustic model a 100-ms fragment.
    """
    if data.size == 0:
        return data
    pad_samples = int(sr * pad_ms / 1000)
    min_samples = int(sr * min_keep_ms / 1000)
    try:
        import webrtcvad  # type: ignore

        vad = webrtcvad.Vad(aggressiveness)
        frame_len = int(sr * frame_ms / 1000)
        if frame_len <= 0 or len(data) < frame_len:
            return data
        pcm = np.clip(data * 32767, -32768, 32767).astype("int16").tobytes()
        n_frames = len(pcm) // (frame_len * 2)
        voiced = []
        for i in range(n_frames):
            frame = pcm[i * frame_len * 2:(i + 1) * frame_len * 2]
            try:
                voiced.append(vad.is_speech(frame, sr))
            except Exception:
                voiced.append(False)
        if not any(voiced):
            return data
        first = next((i for i, v in enumerate(voiced) if v), 0)
        last = first
        for j in range(len(voiced) - 1, -1, -1):
            if voiced[j]:
                last = j
                break
        start = max(0, first * frame_len - pad_samples)
        end = min(len(data), (last + 1) * frame_len + pad_samples)
        if end - start < min_samples:
            return data
        return data[start:end]
    except Exception:
        if data.size < int(sr * 0.05):
            return data
        win = max(1, int(sr * 0.02))
        rms = np.sqrt(np.convolve(data * data, np.ones(win) / win, mode="same"))
        thr = max(1e-4, float(rms.max()) * 0.05)
        mask = rms > thr
        if not mask.any():
            return data
        idx = np.where(mask)[0]
        start = max(0, idx[0] - pad_samples)
        end = min(len(data), idx[-1] + 1 + pad_samples)
        if end - start < min_samples:
            return data
        return data[start:end]


def denoise(data: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Apply noisereduce if installed; otherwise return input unchanged."""
    if data.size == 0:
        return data
    try:
        import noisereduce as nr  # type: ignore

        return nr.reduce_noise(y=data, sr=sr).astype("float32")
    except Exception:
        return data


def preprocess(path: Path, *, denoise_audio: bool = True) -> Path:
    """Read audio from `path`, apply preprocessing in-memory, and write to a temp WAV file.

    Returns the path to the cleaned WAV (under data/preprocessed/).
    """
    raw = load_audio_16k_mono(path)
    cleaned = trim_silence(raw, sr=16000)
    if denoise_audio:
        cleaned = denoise(cleaned, sr=16000)
    out_dir = path.parent / "preprocessed"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (path.stem + "_16k.wav")
    sf.write(str(out_path), cleaned, 16000, subtype="PCM_16")
    return out_path


def convert_to_wav_16k(src: Path, dst: Path, ffmpeg_bin: str = "ffmpeg") -> Path:
    """Convert any audio container (webm, ogg, mp4, m4a, ...) to 16kHz mono WAV.

    Falls back to ``load_audio_16k_mono`` + ``soundfile.write`` if ffmpeg is
    unavailable or fails. The returned path is always ``dst``.
    """
    import shutil
    import subprocess

    dst.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which(ffmpeg_bin):
        cmd = [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-i", str(src),
            "-ac", "1",
            "-ar", "16000",
            "-f", "wav",
            str(dst),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=30)
            if dst.exists() and dst.stat().st_size > 44:
                return dst
        except Exception:
            pass  # fall through to scipy/soundfile
    # Fallback: read with soundfile and re-write. Works for WAV/FLAC/OGG (FLAC).
    data = load_audio_16k_mono(src)
    sf.write(str(dst), data, 16000, subtype="PCM_16")
    return dst
