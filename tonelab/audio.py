"""Local audio decode, analysis conversion, and encoding."""

from __future__ import annotations

from pathlib import Path
from math import gcd
from hashlib import sha256
from tempfile import NamedTemporaryFile
import json
import os
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf


def load_audio(path: str | Path, *, always_2d: bool = False) -> tuple[np.ndarray, int]:
    try:
        audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=always_2d)
    except Exception as exc:  # libsndfile reports platform-dependent exception types
        raise RuntimeError(
            f"Could not decode {path!s} locally with libsndfile. "
            "For unsupported codecs, convert to WAV/FLAC with a local ffmpeg build."
        ) from exc
    audio = np.nan_to_num(audio, copy=False)
    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {path}")
    return audio, int(sample_rate)


def analysis_mono(audio: np.ndarray, sample_rate: int, target_rate: int = 22_050) -> tuple[np.ndarray, int]:
    mono = np.mean(audio, axis=1) if audio.ndim == 2 else audio
    mono = np.asarray(mono, dtype=np.float32)
    if sample_rate == target_rate:
        return mono, sample_rate
    factor = gcd(sample_rate, target_rate)
    converted = resample_poly(mono, target_rate // factor, sample_rate // factor)
    return np.asarray(converted, dtype=np.float32), target_rate


def audio_stats(audio: np.ndarray) -> tuple[float, float]:
    mono = np.mean(audio, axis=1) if audio.ndim == 2 else audio
    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    return peak, rms


def audio_fingerprint(audio: np.ndarray, sample_rate: int) -> dict[str, object]:
    """Hash canonical decoded PCM, independent of file tags/container bytes."""
    canonical = np.ascontiguousarray(np.nan_to_num(audio), dtype="<f4")
    channels = int(canonical.shape[1]) if canonical.ndim == 2 else 1
    frames = int(canonical.shape[0])
    metadata = {
        "sample_rate": int(sample_rate),
        "channels": channels,
        "frames": frames,
        "sample_format": "float32le",
    }
    digest = sha256()
    digest.update(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("ascii"))
    raw = memoryview(canonical).cast("B")
    for offset in range(0, len(raw), 4 * 1024 * 1024):
        digest.update(raw[offset : offset + 4 * 1024 * 1024])
    return {
        "algorithm": "sha256-decoded-pcm-f32le-v1",
        "value": digest.hexdigest(),
        **metadata,
    }


def write_audio(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    """Atomically encode and replace an audio output."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=output.parent,
            prefix=f".{output.stem}.",
            suffix=output.suffix,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        sf.write(str(temporary), np.clip(audio, -1.0, 1.0), sample_rate, subtype="PCM_16")
        os.replace(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
