"""Offline graph traversal and beat-synchronous WAV rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from datetime import datetime, timezone
import numpy as np

from .audio import audio_fingerprint, load_audio, write_audio
from .schema import (
    PLAN_SCHEMA_VERSION,
    check_analysis,
    check_graph,
    finalize_artifact,
    read_json,
    write_json,
)
from .traversal import TraversalConfig, make_plan


def _equal_power_join(left: np.ndarray, right: np.ndarray, overlap: int) -> np.ndarray:
    overlap = min(overlap, len(left), len(right))
    if overlap <= 0:
        return np.concatenate((left, right), axis=0)
    phase = np.linspace(0.0, np.pi / 2.0, overlap, endpoint=True, dtype=np.float64)
    fade_out = np.cos(phase)
    fade_in = np.sin(phase)
    if left.ndim == 2:
        fade_out = fade_out[:, None]
        fade_in = fade_in[:, None]
    mixed = left[-overlap:] * fade_out + right[:overlap] * fade_in
    return np.concatenate((left[:-overlap], mixed, right[overlap:]), axis=0)


def render_from_plan(audio: np.ndarray, sample_rate: int, plan: dict[str, Any], *, crossfade_ms: float = 10.0) -> np.ndarray:
    rendered: np.ndarray | None = None
    overlap = max(0, int(round(crossfade_ms * sample_rate / 1000.0)))
    for decision in plan["decisions"]:
        start = int(round(float(decision["source_start"]) * sample_rate))
        length = int(round(float(decision["source_duration"]) * sample_rate))
        chunk = audio[start : min(len(audio), start + length)]
        if len(chunk) == 0:
            continue
        rendered = chunk.copy() if rendered is None else _equal_power_join(rendered, chunk, overlap)
    if rendered is None:
        raise ValueError("Plan produced no audio chunks")
    return np.asarray(rendered, dtype=np.float32)


def _annotate_rendered_decisions(
    plan: dict[str, Any],
    *,
    sample_rate: int,
    source_frames: int,
    target_samples: int,
    crossfade_ms: float,
) -> None:
    """Attach concrete sample placement and discard decisions beyond the trim."""
    requested_overlap = max(0, int(round(crossfade_ms * sample_rate / 1000.0)))
    output_length = 0
    kept: list[dict[str, Any]] = []
    for decision in plan["decisions"]:
        source_start = int(round(float(decision["source_start"]) * sample_rate))
        requested_length = int(round(float(decision["source_duration"]) * sample_rate))
        source_length = max(0, min(requested_length, source_frames - source_start))
        if source_length == 0:
            continue
        overlap = min(requested_overlap, output_length, source_length)
        output_start = output_length - overlap
        if output_start >= target_samples:
            break
        output_end = min(target_samples, output_start + source_length)
        used_source_length = output_end - output_start
        decision["render"] = {
            "source_start_sample": source_start,
            "source_end_sample": source_start + used_source_length,
            "output_start_sample": output_start,
            "output_end_sample": output_end,
            "crossfade_samples": overlap,
        }
        kept.append(decision)
        output_length = output_start + source_length
        if output_end >= target_samples:
            break
    plan["decisions"] = kept


def render_remix(
    input_audio: str | Path,
    analysis: dict[str, Any],
    graph: dict[str, Any],
    *,
    minutes: float,
    seed: int,
    output_path: str | Path,
    plan_path: str | Path | None = None,
    crossfade_ms: float = 10.0,
    traversal_config: TraversalConfig | None = None,
    allow_source_mismatch: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    analysis_errors = check_analysis(analysis)
    graph_errors = check_graph(graph, analysis)
    if analysis_errors or graph_errors:
        raise ValueError("Invalid linked artifacts: " + "; ".join([*analysis_errors, *graph_errors][:10]))
    audio, sample_rate = load_audio(input_audio, always_2d=True)
    actual_fingerprint = audio_fingerprint(audio, sample_rate)
    expected_fingerprint = analysis.get("source_fingerprint")
    if expected_fingerprint and actual_fingerprint != expected_fingerprint and not allow_source_mismatch:
        raise ValueError(
            "Input audio fingerprint does not match the analysis artifact. "
            "Use --allow-source-mismatch only when this is intentional."
        )
    requested_seconds = minutes * 60.0
    planning_seconds = requested_seconds
    target_samples = int(round(requested_seconds * sample_rate))
    # Overlap shortens the concatenation slightly. Extend the deterministic plan
    # until enough source material exists, then trim to the exact requested size.
    for _ in range(4):
        plan = make_plan(analysis, graph, planning_seconds, seed=seed, config=traversal_config)
        rendered = render_from_plan(audio, sample_rate, plan, crossfade_ms=crossfade_ms)
        deficit = target_samples - len(rendered)
        if deficit <= 0:
            break
        planning_seconds += deficit / sample_rate + 0.05
    if len(rendered) < target_samples:
        raise RuntimeError("Could not generate enough source decisions for the requested render duration")
    rendered = rendered[:target_samples]
    _annotate_rendered_decisions(
        plan,
        sample_rate=sample_rate,
        source_frames=len(audio),
        target_samples=target_samples,
        crossfade_ms=crossfade_ms,
    )
    plan["traversal_duration"] = plan["actual_duration"]
    plan["requested_duration"] = requested_seconds
    plan["rendered_duration"] = len(rendered) / sample_rate
    plan["input_audio"] = str(Path(input_audio).resolve())
    plan["crossfade_ms"] = crossfade_ms
    plan["created_utc"] = datetime.now(timezone.utc).isoformat()
    plan["render"] = {
        "sample_rate": sample_rate,
        "channels": int(audio.shape[1]),
        "sample_count": len(rendered),
        "source_fingerprint_verified": bool(expected_fingerprint and actual_fingerprint == expected_fingerprint),
    }
    finalize_artifact(plan, "plan", PLAN_SCHEMA_VERSION)
    write_audio(output_path, rendered, sample_rate)
    if plan_path is not None:
        write_json(plan_path, plan)
    return plan, rendered


def render_remix_files(
    input_audio: str | Path,
    analysis_path: str | Path,
    graph_path: str | Path,
    **kwargs: Any,
) -> tuple[dict[str, Any], np.ndarray]:
    return render_remix(input_audio, read_json(analysis_path), read_json(graph_path), **kwargs)
