"""Onset-envelope beat tracking and lightweight meter inference."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .features import FrameFeatures


@dataclass(slots=True)
class BeatTrack:
    frames: np.ndarray
    bpm: float
    tempo_confidence: float
    meter: int
    meter_phase: int
    meter_confidence: float


def estimate_tempo(onset: np.ndarray, frame_rate: float, min_bpm: float = 40.0, max_bpm: float = 240.0) -> tuple[float, float]:
    centred = onset - np.mean(onset)
    autocorrelation = np.correlate(centred, centred, mode="full")[len(centred) - 1 :]
    minimum_lag = max(1, int(round(frame_rate * 60.0 / max_bpm)))
    maximum_lag = min(len(autocorrelation) - 1, int(round(frame_rate * 60.0 / min_bpm)))
    if maximum_lag <= minimum_lag or autocorrelation[0] <= 1e-12:
        return 120.0, 0.0
    lags = np.arange(minimum_lag, maximum_lag + 1)
    bpms = 60.0 * frame_rate / lags
    prior = np.exp(-0.5 * (np.log2(bpms / 120.0) / 0.8) ** 2)
    scores = np.maximum(0.0, autocorrelation[lags]) * prior
    best = int(np.argmax(scores))
    confidence = float(np.clip(scores[best] / max(float(autocorrelation[0]), 1e-12), 0.0, 1.0))
    return float(bpms[best]), confidence


def _walk_beats(onset: np.ndarray, period: float, seed: int, direction: int) -> list[int]:
    result: list[int] = []
    current = float(seed)
    radius = max(1, int(round(period * 0.22)))
    while True:
        expected = current + direction * period
        if expected < 0 or expected >= len(onset):
            break
        low = max(0, int(round(expected)) - radius)
        high = min(len(onset), int(round(expected)) + radius + 1)
        candidates = np.arange(low, high)
        proximity = ((candidates - expected) / max(radius, 1)) ** 2
        local = onset[candidates] - 0.12 * proximity
        chosen = int(candidates[int(np.argmax(local))])
        if chosen == int(round(current)):
            chosen = int(np.clip(round(expected), 0, len(onset) - 1))
        result.append(chosen)
        current = float(chosen)
    return result


def infer_meter(onset_at_beats: np.ndarray) -> tuple[int, int, float]:
    if len(onset_at_beats) < 6:
        return 4, 0, 0.0
    best: tuple[float, int, int] = (-np.inf, 4, 0)
    second = -np.inf
    spread = max(float(np.std(onset_at_beats)), 1e-6)
    for meter in (3, 4):
        for phase in range(meter):
            down = onset_at_beats[np.arange(len(onset_at_beats)) % meter == phase]
            other = onset_at_beats[np.arange(len(onset_at_beats)) % meter != phase]
            score = (float(np.mean(down)) - float(np.mean(other))) / spread
            score += 0.03 if meter == 4 else 0.0
            if score > best[0]:
                second = best[0]
                best = (score, meter, phase)
            elif score > second:
                second = score
    confidence = float(np.clip((best[0] - second) / 0.5, 0.0, 1.0))
    return best[1], best[2], confidence


def track_beats(frames: FrameFeatures, sample_rate: int) -> BeatTrack:
    frame_rate = sample_rate / frames.hop_length
    bpm, tempo_confidence = estimate_tempo(frames.onset_strength, frame_rate)
    period = max(2.0, 60.0 * frame_rate / bpm)
    seed = int(np.argmax(frames.onset_strength))
    backward = _walk_beats(frames.onset_strength, period, seed, -1)
    forward = _walk_beats(frames.onset_strength, period, seed, 1)
    beat_frames = np.array(sorted(set(reversed(backward)) | {seed} | set(forward)), dtype=int)
    # The set operation loses intended ordering but sorted restores time order.
    if beat_frames.size < 2:
        beat_frames = np.arange(0, len(frames.times), max(1, int(round(period))), dtype=int)
    onset_values = frames.onset_strength[np.clip(beat_frames, 0, len(frames.onset_strength) - 1)]
    meter, phase, meter_confidence = infer_meter(onset_values)
    return BeatTrack(beat_frames, bpm, tempo_confidence, meter, phase, meter_confidence)


def beat_objects(track: BeatTrack, frames: FrameFeatures, audio_duration: float) -> list[dict[str, object]]:
    starts = frames.times[np.clip(track.frames, 0, len(frames.times) - 1)]
    starts = starts[(starts >= 0.0) & (starts < audio_duration)]
    if len(starts) < 2:
        raise ValueError("Could not find at least two beats")
    median_duration = float(np.median(np.diff(starts)))
    origin = track.meter_phase if track.meter_phase == 0 else track.meter_phase - track.meter
    result: list[dict[str, object]] = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else min(audio_duration, start + median_duration)
        if end <= start:
            continue
        frame = int(track.frames[min(index, len(track.frames) - 1)])
        onset_confidence = float(np.clip(frames.onset_strength[frame] / 1.25, 0.0, 1.0))
        result.append(
            {
                "index": len(result),
                "start": float(start),
                "duration": float(end - start),
                "confidence": float(0.65 * onset_confidence + 0.35 * track.tempo_confidence),
                "bar_index": int((index - origin) // track.meter),
                "beat_in_bar": int((index - origin) % track.meter),
                "segment_indices": [],
            }
        )
    return result


def bar_objects(beats: list[dict[str, object]], meter_confidence: float) -> list[dict[str, object]]:
    grouped: dict[int, list[dict[str, object]]] = {}
    for beat in beats:
        grouped.setdefault(int(beat["bar_index"]), []).append(beat)
    bars: list[dict[str, object]] = []
    for _, members in sorted(grouped.items()):
        start = float(members[0]["start"])
        last = members[-1]
        end = float(last["start"]) + float(last["duration"])
        bars.append({"index": len(bars), "start": start, "duration": end - start, "confidence": meter_confidence})
    return bars


def tatum_objects(beats: list[dict[str, object]]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for beat in beats:
        half = float(beat["duration"]) / 2.0
        for offset in (0.0, half):
            result.append(
                {
                    "index": len(result),
                    "start": float(beat["start"]) + offset,
                    "duration": half,
                    "confidence": float(beat["confidence"]) * 0.65,
                }
            )
    return result

