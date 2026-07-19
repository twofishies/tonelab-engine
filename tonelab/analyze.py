"""End-to-end offline analysis orchestration."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import platform
import numpy as np
from scipy.signal import find_peaks

from . import __version__
from .audio import analysis_mono, audio_fingerprint, audio_stats, load_audio
from .beats import bar_objects, tatum_objects
from .features import add_context_descriptors, aggregate_interval, beat_boundary_descriptors, extract_frame_features
from .meter import LOCAL_METER_METHOD, LocalMeterConfig, analyze_local_meter
from .schema import ANALYSIS_SCHEMA_VERSION, finalize_artifact, write_json
from .segments import build_segments
from .rhythm import analyze_rhythm, rhythm_beat_objects


def _sections(
    beats: list[dict[str, object]],
    duration: float,
    rhythm_novelty: np.ndarray | None = None,
    rhythm_novelty_weight: float = 0.0,
) -> list[dict[str, object]]:
    if len(beats) < 24:
        return [{"index": 0, "start": 0.0, "duration": duration, "confidence": 0.25, "label": "section_0"}]
    vectors = np.array(
        [beat["descriptor"]["context_timbre"] + beat["descriptor"]["context_chroma"] for beat in beats],  # type: ignore[index,operator]
        dtype=float,
    )
    median = np.median(vectors, axis=0)
    scale = np.percentile(vectors, 75, axis=0) - np.percentile(vectors, 25, axis=0)
    normalised = (vectors - median) / np.where(scale > 1e-6, scale, 1.0)
    feature_novelty = np.linalg.norm(np.diff(normalised, axis=0), axis=1)
    feature_norm = feature_novelty / max(float(np.max(feature_novelty)), 1e-6)
    if rhythm_novelty is not None and rhythm_novelty_weight > 0.0 and len(rhythm_novelty) >= len(beats):
        rhythm_norm = np.asarray(rhythm_novelty[1 : len(beats)], dtype=float)
        rhythm_norm = rhythm_norm / max(float(np.max(rhythm_norm)), 1e-6)
        novelty = (1.0 - rhythm_novelty_weight) * feature_norm + rhythm_novelty_weight * rhythm_norm
    else:
        rhythm_norm = None
        novelty = feature_norm
    minimum = 12
    peaks, properties = find_peaks(novelty, distance=minimum, prominence=max(0.25, float(np.std(novelty))))
    cut_indices = [0, *[int(index + 1) for index in peaks], len(beats)]
    result: list[dict[str, object]] = []
    for left, right in zip(cut_indices[:-1], cut_indices[1:]):
        start = float(beats[left]["start"])
        end = duration if right == len(beats) else float(beats[right]["start"])
        prominence_index = max(0, left - 1)
        confidence = 0.35 if left == 0 else float(np.clip(novelty[prominence_index] / max(np.max(novelty), 1e-6), 0.0, 1.0))
        section: dict[str, object] = {
            "index": len(result),
            "start": start,
            "duration": end - start,
            "confidence": confidence,
            "label": f"section_{len(result)}",
        }
        if left > 0:
            section["novelty_components"] = {
                "feature": float(feature_norm[prominence_index]),
                "rhythm": float(rhythm_norm[prominence_index]) if rhythm_norm is not None else None,
            }
        result.append(section)
    return result


def analyze_file(
    input_path: str | Path,
    *,
    analysis_sample_rate: int = 22_050,
    rhythm_backend: str = "builtin",
    tempo: float | None = None,
    meter: int | None = None,
    first_downbeat: float | None = None,
    local_meter: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
) -> dict[str, object]:
    source = Path(input_path).resolve()
    original, original_rate = load_audio(source, always_2d=True)
    mono, sample_rate = analysis_mono(original, original_rate, analysis_sample_rate)
    duration = len(original) / original_rate
    peak, rms = audio_stats(original)
    source_fingerprint = audio_fingerprint(original, original_rate)
    frames = extract_frame_features(mono, sample_rate)
    rhythm = analyze_rhythm(
        source,
        mono,
        sample_rate,
        frames,
        duration,
        backend=rhythm_backend,
        tempo=tempo,
        meter=meter,
        first_downbeat=first_downbeat,
    )
    beats = rhythm_beat_objects(rhythm, duration)
    meter_config = LocalMeterConfig.from_mapping(local_meter)
    # Explicit meter/downbeat overrides keep the legacy single-metre projection;
    # local metre analysis would otherwise silently contradict the override.
    run_local_meter = meter_config.enabled and meter is None and first_downbeat is None and len(beats) >= 8
    local_result = None
    if run_local_meter:
        beat_starts = np.array([float(beat["start"]) for beat in beats], dtype=float)
        beat_durations = np.array([float(beat["duration"]) for beat in beats], dtype=float)
        local_result = analyze_local_meter(
            frames, sample_rate, beat_starts, beat_durations, rhythm.bpm, duration, meter_config
        )
    segments = build_segments(frames, beats, duration)
    for beat in beats:
        descriptor = aggregate_interval(frames, float(beat["start"]), float(beat["duration"]))
        beat["descriptor"] = {
            "pitches": descriptor["pitches"],
            "timbre": descriptor["timbre"],
            "spectral": descriptor["spectral"],
            "loudness_db": descriptor["loudness_db"],
            "duration": beat["duration"],
            "boundary": beat_boundary_descriptors(
                frames,
                mono,
                sample_rate,
                float(beat["start"]),
                float(beat["duration"]),
            ),
        }
    add_context_descriptors(beats)
    if local_result is not None:
        bar_lookup: dict[int, int] = {}
        for bar in local_result.bars:
            for pulse in range(int(bar["start_pulse"]), int(bar["start_pulse"]) + int(bar["cycle_pulses"])):
                bar_lookup[pulse] = int(bar["index"])
        for index, (beat, assignment) in enumerate(zip(beats, local_result.beat_assignments)):
            beat.update(assignment)
            local = assignment["local_meter"]
            if local is not None:
                # Legacy projection: beat_in_bar becomes the local cycle position.
                beat["beat_in_bar"] = int(local["position_in_cycle"])
                beat["bar_index"] = bar_lookup.get(index)
            else:
                # No defensible bar projection: explicit null rather than an
                # invented confident position.
                beat["beat_in_bar"] = None
                beat["bar_index"] = None
    warnings: list[str] = []
    median_beat_confidence = float(np.median([beat["confidence"] for beat in beats]))
    if "tempo" in rhythm.overrides and median_beat_confidence < 0.2:
        warnings.append("override_grid_low_onset_support")
    elif rhythm.tempo_confidence < 0.08 or median_beat_confidence < 0.2:
        warnings.append("weak_beat_tracking")
    if rhythm.meter_confidence < 0.15 and meter is None and first_downbeat is None:
        warnings.append("unstable_bar_estimation")
    if rms < 1e-4:
        warnings.append("very_low_signal_level")
    if local_result is not None:
        warnings.extend(warning for warning in local_result.warnings if warning not in warnings)
    result: dict[str, object] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "generator": {
            "name": "tonelab-engine",
            "version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "source_fingerprint": source_fingerprint,
        "analysis_config": {
            "sample_rate": analysis_sample_rate,
            "n_fft": frames.n_fft,
            "hop_length": frames.hop_length,
            "rhythm_backend": rhythm.backend,
            "rhythm_backend_metadata": rhythm.backend_metadata,
            "rhythm_overrides": rhythm.overrides,
            "feature_backend": "builtin-stft-boundary-v2",
            "boundary_window_seconds": 0.08,
            "local_meter": {**meter_config.to_dict(), "applied": local_result is not None},
            **({"profile": profile} if profile is not None else {}),
        },
        "track": {
            "path": str(source),
            "filename": source.name,
            "duration": duration,
            "sample_rate": original_rate,
            "analysis_sample_rate": sample_rate,
            "channels": int(original.shape[1]),
            "peak": peak,
            "rms": rms,
            "dc_offset": float(np.mean(original, dtype=np.float64)),
            "clipping_samples": int(np.count_nonzero(np.abs(original) >= 0.9999)),
            "decode_backend": "soundfile/libsndfile",
            "tempo": rhythm.bpm,
            "tempo_confidence": rhythm.tempo_confidence,
            "tempo_source": "override" if "tempo" in rhythm.overrides else "estimated",
            "meter": rhythm.meter,
            "meter_confidence": rhythm.meter_confidence,
            "meter_source": "override" if "meter" in rhythm.overrides else "estimated",
            "downbeat_source": "override" if "first_downbeat" in rhythm.overrides else "estimated",
            "rhythm_backend": rhythm.backend,
            "loudness_normalisation": "none",
            **({"meter_summary": local_result.summary} if local_result is not None else {}),
        },
        "bars": local_result.bars if local_result is not None else bar_objects(beats, rhythm.meter_confidence),
        "beats": beats,
        "tatums": tatum_objects(beats),
        "sections": _sections(
            beats,
            duration,
            rhythm_novelty=local_result.beat_novelty if local_result is not None else None,
            rhythm_novelty_weight=meter_config.rhythm_novelty_weight if local_result is not None else 0.0,
        ),
        "segments": segments,
        "warnings": warnings,
    }
    if local_result is not None:
        result["rhythm"] = {
            "analysis_method": LOCAL_METER_METHOD,
            "pulse_bpm": local_result.pulse_bpm,
            "tactus_hypotheses": local_result.tactus,
            "meter_summary": local_result.summary,
            "windows": local_result.windows,
        }
        result["rhythm_regions"] = local_result.regions
    return finalize_artifact(result, "analysis", ANALYSIS_SCHEMA_VERSION)


def analyze_to_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    analysis_sample_rate: int = 22_050,
    rhythm_backend: str = "builtin",
    tempo: float | None = None,
    meter: int | None = None,
    first_downbeat: float | None = None,
    local_meter: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
) -> dict[str, object]:
    result = analyze_file(
        input_path,
        analysis_sample_rate=analysis_sample_rate,
        rhythm_backend=rhythm_backend,
        tempo=tempo,
        meter=meter,
        first_downbeat=first_downbeat,
        local_meter=local_meter,
        profile=profile,
    )
    write_json(output_path, result)
    return result
