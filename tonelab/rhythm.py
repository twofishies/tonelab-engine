"""Pluggable rhythm backends and explicit musical-time overrides."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import importlib.util
import numpy as np

from .audio import analysis_mono
from .beats import beat_objects, infer_meter, track_beats
from .features import FrameFeatures


BACKENDS = ("builtin", "madmom", "essentia")


class RhythmBackendUnavailable(RuntimeError):
    """Raised when an explicitly selected optional local backend is missing."""


@dataclass(slots=True)
class RhythmResult:
    beat_times: np.ndarray
    beat_confidences: np.ndarray
    beat_in_bar: np.ndarray
    bar_indices: np.ndarray
    bpm: float
    tempo_confidence: float
    meter: int
    meter_confidence: float
    backend: str
    backend_metadata: dict[str, Any]
    overrides: dict[str, Any]


def backend_available(name: str) -> bool:
    if name == "builtin":
        return True
    if name == "madmom":
        return importlib.util.find_spec("madmom") is not None
    if name == "essentia":
        return importlib.util.find_spec("essentia") is not None
    return False


def _positions_from_origin(count: int, meter: int, origin: int) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(count)
    positions = np.mod(indices - origin, meter).astype(int)
    bars = ((indices - origin) // meter).astype(int)
    bars -= int(np.min(bars, initial=0))
    return positions, bars


def _onset_confidences(times: np.ndarray, frames: FrameFeatures) -> np.ndarray:
    indices = np.searchsorted(frames.times, times)
    indices = np.clip(indices, 0, len(frames.times) - 1)
    left = np.clip(indices - 1, 0, len(frames.times) - 1)
    choose_left = np.abs(frames.times[left] - times) < np.abs(frames.times[indices] - times)
    indices = np.where(choose_left, left, indices)
    return np.clip(frames.onset_strength[indices] / 1.25, 0.0, 1.0)


def _builtin_result(frames: FrameFeatures, sample_rate: int, duration: float) -> RhythmResult:
    track = track_beats(frames, sample_rate)
    objects = beat_objects(track, frames, duration)
    return RhythmResult(
        beat_times=np.array([beat["start"] for beat in objects], dtype=float),
        beat_confidences=np.array([beat["confidence"] for beat in objects], dtype=float),
        beat_in_bar=np.array([beat["beat_in_bar"] for beat in objects], dtype=int),
        bar_indices=np.array([beat["bar_index"] for beat in objects], dtype=int),
        bpm=track.bpm,
        tempo_confidence=track.tempo_confidence,
        meter=track.meter,
        meter_confidence=track.meter_confidence,
        backend="builtin",
        backend_metadata={
            "algorithm": "spectral-flux-autocorrelation-v1",
            "analysis_frame_rate": sample_rate / frames.hop_length,
        },
        overrides={},
    )


def _madmom_result(source: Path, frames: FrameFeatures) -> RhythmResult:
    try:
        from madmom.features.downbeats import DBNDownBeatTrackingProcessor, RNNDownBeatProcessor
    except Exception as exc:
        raise RhythmBackendUnavailable(
            "The madmom backend is not installed or could not load. Install madmom in a compatible local "
            "Python environment; it is optional and currently has limited support on recent Windows/Python releases."
        ) from exc
    try:
        activations = np.asarray(RNNDownBeatProcessor()(str(source)), dtype=float)
        decoded = np.asarray(
            DBNDownBeatTrackingProcessor(beats_per_bar=[3, 4], fps=100)(activations),
            dtype=float,
        )
    except Exception as exc:
        raise RuntimeError(f"madmom downbeat analysis failed for {source}: {exc}") from exc
    if decoded.ndim != 2 or decoded.shape[0] < 2 or decoded.shape[1] < 2:
        raise RuntimeError("madmom did not return at least two decoded beats")
    times = decoded[:, 0]
    positions = np.maximum(0, np.rint(decoded[:, 1]).astype(int) - 1)
    meter = int(max(2, np.max(positions) + 1))
    bar_indices = np.zeros(len(times), dtype=int)
    for index in range(1, len(times)):
        bar_indices[index] = bar_indices[index - 1] + int(positions[index] <= positions[index - 1])
    activation_indices = np.clip(np.rint(times * 100).astype(int), 0, len(activations) - 1)
    beat_confidence = np.max(activations[activation_indices, :2], axis=1)
    downbeat_rows = positions == 0
    meter_confidence = float(np.mean(activations[activation_indices[downbeat_rows], 1])) if np.any(downbeat_rows) else 0.0
    bpm = float(60.0 / np.median(np.diff(times)))
    return RhythmResult(
        beat_times=times,
        beat_confidences=np.clip(beat_confidence, 0.0, 1.0),
        beat_in_bar=positions,
        bar_indices=bar_indices,
        bpm=bpm,
        tempo_confidence=float(np.clip(np.mean(beat_confidence), 0.0, 1.0)),
        meter=meter,
        meter_confidence=float(np.clip(meter_confidence, 0.0, 1.0)),
        backend="madmom",
        backend_metadata={
            "algorithm": "RNNDownBeatProcessor+DBNDownBeatTrackingProcessor",
            "activation_fps": 100,
            "modelled_beats_per_bar": [3, 4],
        },
        overrides={},
    )


def _essentia_result(audio: np.ndarray, sample_rate: int, frames: FrameFeatures) -> RhythmResult:
    try:
        from essentia.standard import RhythmExtractor2013
    except Exception as exc:
        raise RhythmBackendUnavailable(
            "The Essentia backend is not installed or could not load. Install the optional local 'essentia' "
            "package on a supported platform, then rerun with --rhythm-backend essentia."
        ) from exc
    audio_44k, _ = analysis_mono(audio, sample_rate, 44_100)
    try:
        bpm, ticks, confidence, estimates, intervals = RhythmExtractor2013(method="multifeature")(audio_44k)
    except Exception as exc:
        raise RuntimeError(f"Essentia RhythmExtractor2013 failed: {exc}") from exc
    times = np.asarray(ticks, dtype=float)
    if len(times) < 2:
        raise RuntimeError("Essentia did not return at least two beats")
    local_confidences = _onset_confidences(times, frames)
    onset_at_beats = local_confidences
    meter, phase, meter_confidence = infer_meter(onset_at_beats)
    origin = phase if phase == 0 else phase - meter
    positions, bars = _positions_from_origin(len(times), meter, origin)
    return RhythmResult(
        beat_times=times,
        beat_confidences=np.clip(0.65 * local_confidences + 0.35 * min(float(confidence) / 5.32, 1.0), 0.0, 1.0),
        beat_in_bar=positions,
        bar_indices=bars,
        bpm=float(bpm),
        tempo_confidence=float(np.clip(float(confidence) / 5.32, 0.0, 1.0)),
        meter=meter,
        meter_confidence=meter_confidence,
        backend="essentia",
        backend_metadata={
            "algorithm": "RhythmExtractor2013",
            "method": "multifeature",
            "required_sample_rate": 44_100,
            "bpm_estimates": np.asarray(estimates, dtype=float).tolist(),
            "bpm_intervals": np.asarray(intervals, dtype=float).tolist(),
            "downbeat_method": "tonelab-accent-heuristic",
        },
        overrides={},
    )


def _apply_overrides(
    result: RhythmResult,
    frames: FrameFeatures,
    duration: float,
    *,
    tempo: float | None,
    meter: int | None,
    first_downbeat: float | None,
) -> RhythmResult:
    if tempo is not None and not 30.0 <= tempo <= 300.0:
        raise ValueError("tempo override must be between 30 and 300 BPM")
    if meter is not None and meter not in range(2, 13):
        raise ValueError("meter override must be between 2 and 12 beats per bar")
    if first_downbeat is not None and not 0.0 <= first_downbeat < duration:
        raise ValueError("first-downbeat override must lie within the track duration")
    times = result.beat_times.copy()
    confidences = result.beat_confidences.copy()
    applied: dict[str, Any] = {}
    if tempo is not None:
        detected_bpm = result.bpm
        detected_confidence = result.tempo_confidence
        period = 60.0 / tempo
        anchor = first_downbeat if first_downbeat is not None else float(times[0])
        minimum_step = int(np.ceil(-anchor / period))
        maximum_step = int(np.floor((duration - anchor - 1e-9) / period))
        times = anchor + np.arange(minimum_step, maximum_step + 1) * period
        times = times[(times >= 0.0) & (times < duration)]
        confidences = _onset_confidences(times, frames)
        result.bpm = float(tempo)
        result.tempo_confidence = 1.0
        applied["tempo"] = {
            "value": float(tempo),
            "grid": "exact",
            "anchor_seconds": anchor,
            "detected_bpm": detected_bpm,
            "detected_confidence": detected_confidence,
        }
    selected_meter = meter if meter is not None else result.meter
    if meter is not None:
        detected_meter = result.meter
        detected_meter_confidence = result.meter_confidence
        result.meter = meter
        applied["meter"] = {"value": meter, "detected_meter": detected_meter, "detected_confidence": detected_meter_confidence}
    if first_downbeat is not None:
        origin = int(np.argmin(np.abs(times - first_downbeat)))
        applied["first_downbeat"] = {
            "requested_seconds": float(first_downbeat),
            "assigned_beat_index": origin,
            "assigned_beat_seconds": float(times[origin]),
            "offset_seconds": float(times[origin] - first_downbeat),
        }
    elif tempo is not None or meter is not None:
        existing_downbeats = np.flatnonzero(result.beat_in_bar == 0)
        previous_time = float(result.beat_times[existing_downbeats[0]]) if existing_downbeats.size else float(result.beat_times[0])
        origin = int(np.argmin(np.abs(times - previous_time)))
    else:
        result.overrides = applied
        return result
    positions, bars = _positions_from_origin(len(times), selected_meter, origin)
    result.beat_times = times
    result.beat_confidences = confidences
    result.beat_in_bar = positions
    result.bar_indices = bars
    result.meter = selected_meter
    if meter is not None or first_downbeat is not None:
        result.meter_confidence = 1.0
    result.overrides = applied
    return result


def analyze_rhythm(
    source: str | Path,
    audio: np.ndarray,
    sample_rate: int,
    frames: FrameFeatures,
    duration: float,
    *,
    backend: str = "builtin",
    tempo: float | None = None,
    meter: int | None = None,
    first_downbeat: float | None = None,
) -> RhythmResult:
    if backend not in BACKENDS:
        raise ValueError(f"Unknown rhythm backend {backend!r}; choose one of {', '.join(BACKENDS)}")
    if backend == "builtin":
        result = _builtin_result(frames, sample_rate, duration)
    elif backend == "madmom":
        result = _madmom_result(Path(source), frames)
    else:
        result = _essentia_result(audio, sample_rate, frames)
    valid = (result.beat_times >= 0.0) & (result.beat_times < duration)
    result.beat_times = result.beat_times[valid]
    result.beat_confidences = result.beat_confidences[valid]
    result.beat_in_bar = result.beat_in_bar[valid]
    result.bar_indices = result.bar_indices[valid]
    if len(result.beat_times) < 2:
        raise RuntimeError(f"{backend} rhythm backend returned fewer than two in-range beats")
    return _apply_overrides(
        result,
        frames,
        duration,
        tempo=tempo,
        meter=meter,
        first_downbeat=first_downbeat,
    )


def rhythm_beat_objects(result: RhythmResult, duration: float) -> list[dict[str, object]]:
    starts = result.beat_times
    median_duration = float(np.median(np.diff(starts)))
    beats: list[dict[str, object]] = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else min(duration, start + median_duration)
        if end <= start:
            continue
        beats.append(
            {
                "index": len(beats),
                "start": float(start),
                "duration": float(end - start),
                "confidence": float(np.clip(result.beat_confidences[index], 0.0, 1.0)),
                "bar_index": int(result.bar_indices[index]),
                "beat_in_bar": int(result.beat_in_bar[index]),
                "segment_indices": [],
            }
        )
    return beats
