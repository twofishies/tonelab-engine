"""Shared frame analysis and interval aggregation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.fft import dct
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import stft


EPSILON = 1e-10


@dataclass(slots=True)
class FrameFeatures:
    times: np.ndarray
    frequencies: np.ndarray
    magnitude: np.ndarray
    onset_strength: np.ndarray
    chroma: np.ndarray
    timbre: np.ndarray
    loudness_db: np.ndarray
    spectral: np.ndarray
    hop_length: int
    n_fft: int


def _spectral_band_matrix(frequencies: np.ndarray, bands: int = 32) -> np.ndarray:
    valid_max = max(80.0, float(frequencies[-1]))
    edges = np.geomspace(40.0, valid_max + 1.0, bands + 1)
    matrix = np.zeros((bands, len(frequencies)), dtype=np.float64)
    for index in range(bands):
        mask = (frequencies >= edges[index]) & (frequencies < edges[index + 1])
        if np.any(mask):
            matrix[index, mask] = 1.0 / np.count_nonzero(mask)
    return matrix


def _chroma_matrix(frequencies: np.ndarray) -> np.ndarray:
    matrix = np.zeros((12, len(frequencies)), dtype=np.float64)
    valid = frequencies >= 27.5
    midi = np.zeros_like(frequencies)
    midi[valid] = 69.0 + 12.0 * np.log2(frequencies[valid] / 440.0)
    classes = np.mod(np.rint(midi).astype(int), 12)
    for pitch_class in range(12):
        bins = valid & (classes == pitch_class)
        matrix[pitch_class, bins] = 1.0
    return matrix


def extract_frame_features(
    audio: np.ndarray,
    sample_rate: int,
    *,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> FrameFeatures:
    """Extract all analysis frames once so later atom aggregation is cheap."""
    if len(audio) < n_fft:
        audio = np.pad(audio, (0, n_fft - len(audio)))
    frequencies, times, spectrum = stft(
        audio,
        fs=sample_rate,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        nfft=n_fft,
        boundary=None,
        padded=True,
    )
    magnitude = np.abs(spectrum).astype(np.float64)
    power = magnitude**2
    log_magnitude = np.log1p(100.0 * magnitude)

    flux = np.sqrt(np.mean(np.maximum(0.0, np.diff(log_magnitude, axis=1, prepend=log_magnitude[:, :1])) ** 2, axis=0))
    local_mean = uniform_filter1d(flux, size=9, mode="nearest")
    onset = np.maximum(0.0, flux - local_mean)
    onset = gaussian_filter1d(onset, sigma=1.0)
    scale = np.percentile(onset, 95) if np.any(onset) else 1.0
    onset = np.clip(onset / max(float(scale), EPSILON), 0.0, 2.0)

    chroma = _chroma_matrix(frequencies) @ power
    chroma /= np.maximum(np.sum(chroma, axis=0, keepdims=True), EPSILON)

    band_energy = _spectral_band_matrix(frequencies) @ power
    log_bands = np.log(np.maximum(band_energy, EPSILON))
    timbre = dct(log_bands, type=2, axis=0, norm="ortho")[:13]

    rms = np.sqrt(np.mean(power, axis=0))
    loudness_db = 20.0 * np.log10(np.maximum(rms, EPSILON))
    energy_sum = np.maximum(np.sum(power, axis=0), EPSILON)
    centroid = np.sum(frequencies[:, None] * power, axis=0) / energy_sum
    bandwidth = np.sqrt(np.sum(((frequencies[:, None] - centroid) ** 2) * power, axis=0) / energy_sum)
    cumulative = np.cumsum(power, axis=0)
    rolloff_indices = np.argmax(cumulative >= 0.85 * cumulative[-1], axis=0)
    rolloff = frequencies[rolloff_indices]
    flatness = np.exp(np.mean(np.log(np.maximum(power, EPSILON)), axis=0)) / np.maximum(np.mean(power, axis=0), EPSILON)
    spectral = np.vstack((centroid / sample_rate, bandwidth / sample_rate, rolloff / sample_rate, flatness))

    return FrameFeatures(
        times=times,
        frequencies=frequencies,
        magnitude=magnitude,
        onset_strength=onset,
        chroma=chroma,
        timbre=timbre,
        loudness_db=loudness_db,
        spectral=spectral,
        hop_length=hop_length,
        n_fft=n_fft,
    )


def interval_indices(frames: FrameFeatures, start: float, duration: float) -> np.ndarray:
    end = start + max(duration, 0.0)
    indices = np.flatnonzero((frames.times >= start) & (frames.times < end))
    if indices.size:
        return indices
    nearest = int(np.argmin(np.abs(frames.times - (start + duration / 2.0))))
    return np.array([nearest], dtype=int)


def aggregate_interval(frames: FrameFeatures, start: float, duration: float) -> dict[str, object]:
    indices = interval_indices(frames, start, duration)
    pitches = np.mean(frames.chroma[:, indices], axis=1)
    pitches /= max(float(np.sum(pitches)), EPSILON)
    timbre = np.mean(frames.timbre[:, indices], axis=1)
    spectral = np.mean(frames.spectral[:, indices], axis=1)
    loudness = frames.loudness_db[indices]
    maximum_at = int(np.argmax(loudness))
    return {
        "pitches": pitches.tolist(),
        "timbre": timbre.tolist(),
        "spectral": spectral.tolist(),
        "loudness_db": float(np.mean(loudness)),
        "loudness_start": float(loudness[0]),
        "loudness_max": float(loudness[maximum_at]),
        "loudness_max_time": float(max(0.0, frames.times[indices[maximum_at]] - start)),
        "loudness_end": float(loudness[-1]),
    }


def _boundary_region(
    frames: FrameFeatures,
    audio: np.ndarray,
    sample_rate: int,
    start: float,
    duration: float,
    *,
    edge: str,
) -> dict[str, object]:
    indices = interval_indices(frames, start, duration)
    sample_start = max(0, int(round(start * sample_rate)))
    sample_end = min(len(audio), max(sample_start + 1, int(round((start + duration) * sample_rate))))
    samples = np.asarray(audio[sample_start:sample_end], dtype=np.float64)
    if samples.size == 0:
        samples = np.zeros(1, dtype=np.float64)
    rms = float(np.sqrt(np.mean(samples**2)))
    signs = np.signbit(samples)
    zero_crossing_rate = float(np.count_nonzero(signs[1:] != signs[:-1]) / max(1, len(samples) - 1))
    if edge == "entry":
        edge_value = float(samples[0])
        edge_slope = float(samples[min(1, len(samples) - 1)] - samples[0])
    else:
        edge_value = float(samples[-1])
        edge_slope = float(samples[-1] - samples[max(0, len(samples) - 2)])
    return {
        "window_start": start,
        "window_duration": duration,
        "loudness_db": float(20.0 * np.log10(max(rms, EPSILON))),
        "spectral": np.mean(frames.spectral[:, indices], axis=1).tolist(),
        "transient_strength": float(np.max(frames.onset_strength[indices])),
        "dc_offset": float(np.mean(samples)),
        "zero_crossing_rate": zero_crossing_rate,
        "edge_value": edge_value,
        "edge_slope": edge_slope,
    }


def beat_boundary_descriptors(
    frames: FrameFeatures,
    audio: np.ndarray,
    sample_rate: int,
    start: float,
    duration: float,
    *,
    window_seconds: float = 0.08,
) -> dict[str, object]:
    """Describe the entry and exit waveform regions of one beat.

    The descriptor is directional: graph transitions compare the source beat's
    exit with the target beat's entry.
    """
    window = min(window_seconds, max(duration, 1.0 / sample_rate))
    end = start + duration
    return {
        "version": "boundary-v1",
        "configured_window_seconds": window_seconds,
        "entry": _boundary_region(frames, audio, sample_rate, start, window, edge="entry"),
        "exit": _boundary_region(frames, audio, sample_rate, max(start, end - window), window, edge="exit"),
    }


def add_context_descriptors(beats: list[dict[str, object]]) -> None:
    if not beats:
        return
    for index, beat in enumerate(beats):
        neighbours = [beats[max(0, index - 1)], beat, beats[min(len(beats) - 1, index + 1)]]
        chroma = np.mean([item["descriptor"]["pitches"] for item in neighbours], axis=0)  # type: ignore[index]
        chroma /= max(float(np.sum(chroma)), EPSILON)
        timbre = np.mean([item["descriptor"]["timbre"] for item in neighbours], axis=0)  # type: ignore[index]
        beat["descriptor"]["context_chroma"] = chroma.tolist()  # type: ignore[index]
        beat["descriptor"]["context_timbre"] = timbre.tolist()  # type: ignore[index]
