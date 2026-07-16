"""Backend-to-backend rhythm diagnostics on one decoded local source."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
import numpy as np

from .audio import analysis_mono, audio_fingerprint, load_audio
from .features import extract_frame_features
from .rhythm import BACKENDS, RhythmBackendUnavailable, RhythmResult, analyze_rhythm
from .schema import finalize_artifact, write_json


def _nearest_distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    indices = np.searchsorted(right, left)
    high = np.clip(indices, 0, len(right) - 1)
    low = np.clip(indices - 1, 0, len(right) - 1)
    return np.minimum(np.abs(left - right[low]), np.abs(left - right[high]))


def _pairwise(left: RhythmResult, right: RhythmResult) -> dict[str, Any]:
    distances = np.concatenate(
        (
            _nearest_distances(left.beat_times, right.beat_times),
            _nearest_distances(right.beat_times, left.beat_times),
        )
    )
    left_downbeats = left.beat_times[left.beat_in_bar == 0]
    right_downbeats = right.beat_times[right.beat_in_bar == 0]
    if len(left_downbeats) and len(right_downbeats):
        downbeat_distances = np.concatenate(
            (_nearest_distances(left_downbeats, right_downbeats), _nearest_distances(right_downbeats, left_downbeats))
        )
        downbeat_agreement = float(np.mean(downbeat_distances <= 0.10))
    else:
        downbeat_agreement = 0.0
    return {
        "left": left.backend,
        "right": right.backend,
        "bpm_absolute_difference": abs(left.bpm - right.bpm),
        "beat_count_difference": abs(len(left.beat_times) - len(right.beat_times)),
        "nearest_beat_median_ms": float(np.median(distances) * 1000.0),
        "nearest_beat_p95_ms": float(np.percentile(distances, 95) * 1000.0),
        "beat_agreement_70ms": float(np.mean(distances <= 0.07)),
        "downbeat_agreement_100ms": downbeat_agreement,
        "meter_match": left.meter == right.meter,
    }


def compare_rhythm_backends(
    input_audio: str | Path,
    backends: Iterable[str] = BACKENDS,
    *,
    analysis_sample_rate: int = 22_050,
) -> dict[str, Any]:
    selected = list(dict.fromkeys(backends))
    unknown = [backend for backend in selected if backend not in BACKENDS]
    if unknown:
        raise ValueError(f"Unknown rhythm backend(s): {', '.join(unknown)}")
    source = Path(input_audio).resolve()
    original, original_rate = load_audio(source, always_2d=True)
    mono, sample_rate = analysis_mono(original, original_rate, analysis_sample_rate)
    frames = extract_frame_features(mono, sample_rate)
    duration = len(original) / original_rate
    successful: dict[str, RhythmResult] = {}
    reports: dict[str, Any] = {}
    for backend in selected:
        try:
            result = analyze_rhythm(source, mono, sample_rate, frames, duration, backend=backend)
            successful[backend] = result
            reports[backend] = {
                "status": "ok",
                "bpm": result.bpm,
                "tempo_confidence": result.tempo_confidence,
                "meter": result.meter,
                "meter_confidence": result.meter_confidence,
                "beat_count": len(result.beat_times),
                "first_beat": float(result.beat_times[0]),
                "last_beat": float(result.beat_times[-1]),
                "backend_metadata": result.backend_metadata,
            }
        except RhythmBackendUnavailable as exc:
            reports[backend] = {"status": "unavailable", "error": str(exc)}
        except Exception as exc:
            reports[backend] = {"status": "failed", "error": str(exc)}
    pairs: list[dict[str, Any]] = []
    names = list(successful)
    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1 :]:
            pairs.append(_pairwise(successful[left_name], successful[right_name]))
    artifact: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_audio": str(source),
        "source_fingerprint": audio_fingerprint(original, original_rate),
        "analysis_sample_rate": sample_rate,
        "backends": reports,
        "pairwise": pairs,
    }
    return finalize_artifact(artifact, "rhythm_comparison", "1.0.0")


def compare_rhythm_backends_file(
    input_audio: str | Path,
    output_path: str | Path,
    backends: Iterable[str] = BACKENDS,
) -> dict[str, Any]:
    result = compare_rhythm_backends(input_audio, backends)
    write_json(output_path, result)
    return result

