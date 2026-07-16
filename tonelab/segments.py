"""Hybrid onset/beat segment boundaries and feature mapping."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from .features import FrameFeatures, aggregate_interval


def segment_boundaries(frames: FrameFeatures, beats: list[dict[str, object]], duration: float) -> np.ndarray:
    hop_seconds = float(np.median(np.diff(frames.times))) if len(frames.times) > 1 else 0.02
    distance = max(1, int(round(0.08 / hop_seconds)))
    threshold = max(0.08, float(np.median(frames.onset_strength) + 0.35 * np.std(frames.onset_strength)))
    peaks, _ = find_peaks(frames.onset_strength, height=threshold, distance=distance)
    onset_times = frames.times[peaks]
    boundaries = [0.0, *onset_times.tolist(), duration]
    for beat in beats:
        beat_time = float(beat["start"])
        if onset_times.size == 0 or float(np.min(np.abs(onset_times - beat_time))) > 0.07:
            boundaries.append(beat_time)
    ordered = np.array(sorted(float(np.clip(item, 0.0, duration)) for item in boundaries))
    keep = np.concatenate(([True], np.diff(ordered) >= 0.04))
    ordered = ordered[keep]
    if ordered[-1] < duration:
        ordered = np.append(ordered, duration)
    return ordered


def build_segments(frames: FrameFeatures, beats: list[dict[str, object]], duration: float) -> list[dict[str, object]]:
    boundaries = segment_boundaries(frames, beats, duration)
    result: list[dict[str, object]] = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if end - start < 0.01:
            continue
        descriptor = aggregate_interval(frames, float(start), float(end - start))
        midpoint = (start + end) / 2.0
        beat_index = next(
            (
                int(beat["index"])
                for beat in beats
                if float(beat["start"]) <= midpoint < float(beat["start"]) + float(beat["duration"])
            ),
            None,
        )
        segment = {
            "index": len(result),
            "start": float(start),
            "duration": float(end - start),
            "confidence": float(np.clip(np.max(frames.onset_strength) / 1.5, 0.0, 1.0)),
            "beat_index": beat_index,
            **descriptor,
        }
        result.append(segment)
    for beat in beats:
        beat_start = float(beat["start"])
        beat_end = beat_start + float(beat["duration"])
        beat["segment_indices"] = [
            int(segment["index"])
            for segment in result
            if float(segment["start"]) < beat_end
            and float(segment["start"]) + float(segment["duration"]) > beat_start
        ]
    return result

