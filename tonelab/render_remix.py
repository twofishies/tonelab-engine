"""Offline rendering with frozen beat/edge semantics and recorded cut treatment."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
import math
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


BoundaryMode = Literal["adaptive", "fixed", "hard"]


@dataclass(frozen=True, slots=True)
class RenderConfig:
    boundary_mode: BoundaryMode = "adaptive"
    crossfade_ms: float = 10.0
    minimum_crossfade_ms: float = 4.0
    maximum_crossfade_ms: float = 30.0
    cut_search_ms: float = 3.0
    maximum_entry_gain_db: float = 3.0
    entry_gain_ramp_ms: float = 50.0
    peak_ceiling: float = 0.999

    def validate(self) -> None:
        if self.boundary_mode not in ("adaptive", "fixed", "hard"):
            raise ValueError("boundary_mode must be adaptive, fixed, or hard")
        if not 0.0 <= self.crossfade_ms <= 100.0:
            raise ValueError("crossfade_ms must be within 0..100")
        if not 0.0 <= self.minimum_crossfade_ms <= self.maximum_crossfade_ms <= 100.0:
            raise ValueError("crossfade limits must satisfy 0 <= minimum <= maximum <= 100")
        if not 0.0 <= self.cut_search_ms <= 10.0:
            raise ValueError("cut_search_ms must be within 0..10")
        if not 0.0 <= self.maximum_entry_gain_db <= 12.0:
            raise ValueError("maximum_entry_gain_db must be within 0..12")
        if not 0.0 < self.peak_ceiling <= 1.0:
            raise ValueError("peak_ceiling must be within (0,1]")


def _equal_power_join(left: np.ndarray, right: np.ndarray, overlap: int) -> np.ndarray:
    overlap = min(overlap, len(left), len(right))
    if overlap <= 0:
        return np.concatenate((left, right), axis=0)
    phase = np.linspace(0.0, np.pi / 2.0, overlap, endpoint=True, dtype=np.float64)
    fade_out = np.cos(phase)[:, None]
    fade_in = np.sin(phase)[:, None]
    mixed = left[-overlap:] * fade_out + right[:overlap] * fade_in
    return np.concatenate((left[:-overlap], mixed, right[overlap:]), axis=0)


def _choose_cut_pair(
    audio: np.ndarray,
    nominal_source_end: int,
    nominal_target_start: int,
    radius: int,
) -> tuple[int, int]:
    """Find nearby source/target cuts with low multichannel value/slope error."""
    if radius <= 0:
        return nominal_source_end, nominal_target_start
    source_candidates = np.arange(
        max(2, nominal_source_end - radius),
        min(len(audio), nominal_source_end + radius + 1),
    )
    target_candidates = np.arange(
        max(0, nominal_target_start - radius),
        min(len(audio) - 1, nominal_target_start + radius + 1),
    )
    if source_candidates.size == 0 or target_candidates.size == 0:
        return nominal_source_end, nominal_target_start
    source_value = audio[source_candidates - 1]
    target_value = audio[target_candidates]
    source_slope = audio[source_candidates - 1] - audio[source_candidates - 2]
    target_slope = audio[target_candidates + 1] - audio[target_candidates]
    value_cost = np.mean((source_value[:, None, :] - target_value[None, :, :]) ** 2, axis=2)
    slope_cost = np.mean((source_slope[:, None, :] - target_slope[None, :, :]) ** 2, axis=2)
    source_offset = np.abs(source_candidates - nominal_source_end)[:, None]
    target_offset = np.abs(target_candidates - nominal_target_start)[None, :]
    movement_cost = 1e-5 * (source_offset + target_offset) / max(radius, 1)
    best = np.unravel_index(int(np.argmin(value_cost + 0.25 * slope_cost + movement_cost)), value_cost.shape)
    return int(source_candidates[best[0]]), int(target_candidates[best[1]])


def _edge_components(decision: dict[str, Any]) -> dict[str, float]:
    components = decision.get("edge", {}).get("components", {})
    return components if isinstance(components, dict) else {}


def _boundary_region(analysis: dict[str, Any] | None, beat_index: int, side: str) -> dict[str, Any] | None:
    if analysis is None or beat_index not in range(len(analysis.get("beats", []))):
        return None
    boundary = analysis["beats"][beat_index].get("descriptor", {}).get("boundary")
    if not isinstance(boundary, dict):
        return None
    region = boundary.get(side)
    return region if isinstance(region, dict) else None


def _adaptive_fade_ms(
    decision: dict[str, Any],
    target_beat: int,
    analysis: dict[str, Any] | None,
    config: RenderConfig,
) -> float:
    components = _edge_components(decision)
    if not components or float(components.get("boundary_fallback", 1.0)) >= 1.0:
        return float(np.clip(config.crossfade_ms, config.minimum_crossfade_ms, config.maximum_crossfade_ms))
    discontinuity = (
        0.45 * float(components.get("boundary_loudness", 0.0))
        + 0.30 * float(components.get("boundary_spectral", 0.0))
        + 0.25 * float(components.get("boundary_waveform_risk", 0.0))
    )
    target = _boundary_region(analysis, target_beat, "entry")
    target_transient = float(np.clip(target.get("transient_strength", 0.0), 0.0, 1.0)) if target else 0.0
    milliseconds = config.crossfade_ms + 12.0 * discontinuity - 6.0 * target_transient
    return float(np.clip(milliseconds, config.minimum_crossfade_ms, config.maximum_crossfade_ms))


def _entry_gain_db(
    analysis: dict[str, Any] | None,
    source_beat: int,
    target_beat: int,
    maximum_db: float,
) -> float:
    source = _boundary_region(analysis, source_beat, "exit")
    target = _boundary_region(analysis, target_beat, "entry")
    if source is None or target is None or maximum_db <= 0:
        return 0.0
    difference = float(source["loudness_db"]) - float(target["loudness_db"])
    return float(np.clip(difference, -maximum_db, maximum_db))


def _apply_entry_gain(chunk: np.ndarray, gain_db: float, sample_rate: int, ramp_ms: float) -> np.ndarray:
    if abs(gain_db) < 1e-9 or len(chunk) == 0:
        return chunk
    ramp_samples = min(len(chunk), max(1, int(round(ramp_ms * sample_rate / 1000.0))))
    initial = 10.0 ** (gain_db / 20.0)
    envelope = np.ones(len(chunk), dtype=np.float64)
    envelope[:ramp_samples] = np.linspace(initial, 1.0, ramp_samples)
    return chunk * envelope[:, None]


def _render_plan(
    audio: np.ndarray,
    sample_rate: int,
    plan: dict[str, Any],
    *,
    analysis: dict[str, Any] | None,
    config: RenderConfig,
    target_samples: int | None,
) -> np.ndarray:
    decisions = plan["decisions"]
    starts = [int(round(float(item["source_start"]) * sample_rate)) for item in decisions]
    ends = [
        min(len(audio), start + int(round(float(item["source_duration"]) * sample_rate)))
        for start, item in zip(starts, decisions)
    ]
    transitions: list[dict[str, Any]] = []
    search_radius = int(round(config.cut_search_ms * sample_rate / 1000.0))
    for index in range(1, len(decisions)):
        previous = decisions[index - 1]
        current = decisions[index]
        edge_type = str(previous["decision_after"])
        sequential = edge_type == "sequential" and int(previous["next_beat"]) == int(current["beat_index"])
        nominal_source_end = ends[index - 1]
        nominal_target_start = starts[index]
        if sequential and abs(nominal_source_end - nominal_target_start) <= 1:
            starts[index] = nominal_source_end
            transition = {
                "mode": "sample_contiguous",
                "edge_type": "sequential",
                "source_beat": int(previous["beat_index"]),
                "target_beat": int(current["beat_index"]),
                "source_cut_nominal_sample": nominal_source_end,
                "source_cut_sample": nominal_source_end,
                "target_cut_nominal_sample": nominal_target_start,
                "target_cut_sample": nominal_source_end,
                "source_adjustment_samples": 0,
                "target_adjustment_samples": nominal_source_end - nominal_target_start,
                "crossfade_samples": 0,
                "crossfade_ms": 0.0,
                "target_entry_gain_db": 0.0,
            }
            transitions.append(transition)
            continue

        source_cut, target_cut = nominal_source_end, nominal_target_start
        gain_db = 0.0
        if config.boundary_mode == "adaptive":
            source_cut, target_cut = _choose_cut_pair(audio, nominal_source_end, nominal_target_start, search_radius)
            fade_ms = _adaptive_fade_ms(previous, int(current["beat_index"]), analysis, config)
            gain_db = _entry_gain_db(
                analysis,
                int(previous["beat_index"]),
                int(current["beat_index"]),
                config.maximum_entry_gain_db,
            )
        elif config.boundary_mode == "fixed":
            fade_ms = config.crossfade_ms
        else:
            fade_ms = 0.0
        ends[index - 1] = source_cut
        starts[index] = target_cut
        transition = {
            "mode": config.boundary_mode,
            "edge_type": edge_type,
            "source_beat": int(previous["beat_index"]),
            "target_beat": int(current["beat_index"]),
            "source_cut_nominal_sample": nominal_source_end,
            "source_cut_sample": source_cut,
            "target_cut_nominal_sample": nominal_target_start,
            "target_cut_sample": target_cut,
            "source_adjustment_samples": source_cut - nominal_source_end,
            "target_adjustment_samples": target_cut - nominal_target_start,
            "crossfade_samples": max(0, int(round(fade_ms * sample_rate / 1000.0))),
            "crossfade_ms": fade_ms,
            "target_entry_gain_db": gain_db,
            "distance_components": _edge_components(previous),
        }
        transitions.append(transition)

    capacity = target_samples if target_samples is not None else sum(
        max(0, end - start) for start, end in zip(starts, ends)
    )
    if capacity <= 0:
        raise ValueError("Plan produced no audio chunks")
    rendered = np.zeros((capacity, audio.shape[1]), dtype=np.float32)
    output_end = 0
    kept: list[dict[str, Any]] = []
    for index, decision in enumerate(decisions):
        start, end = starts[index], ends[index]
        if end <= start:
            continue
        chunk = np.asarray(audio[start:end], dtype=np.float64)
        incoming = transitions[index - 1] if index > 0 else None
        gain_db = float(incoming["target_entry_gain_db"]) if incoming else 0.0
        chunk = _apply_entry_gain(chunk, gain_db, sample_rate, config.entry_gain_ramp_ms)
        overlap = 0 if incoming is None else min(int(incoming["crossfade_samples"]), output_end, len(chunk))
        output_start = output_end - overlap
        available = capacity - output_start
        if available <= 0:
            break
        if len(chunk) > available:
            chunk = chunk[:available]
            end = start + len(chunk)
            overlap = min(overlap, len(chunk))
        if overlap:
            phase = np.linspace(0.0, np.pi / 2.0, overlap, endpoint=True)
            fade_out = np.cos(phase)[:, None]
            fade_in = np.sin(phase)[:, None]
            existing = np.asarray(rendered[output_start : output_start + overlap], dtype=np.float64)
            rendered[output_start : output_start + overlap] = np.asarray(
                existing * fade_out + chunk[:overlap] * fade_in,
                dtype=np.float32,
            )
        remainder_start = output_start + overlap
        remainder = np.asarray(chunk[overlap:], dtype=np.float32)
        rendered[remainder_start : remainder_start + len(remainder)] = remainder
        output_end = output_start + len(chunk)
        if incoming is not None:
            incoming["crossfade_samples"] = overlap
            incoming["crossfade_ms"] = overlap * 1000.0 / sample_rate
            decisions[index - 1]["transition_render"] = incoming
        decision["render"] = {
            "source_start_sample": start,
            "source_end_sample": start + len(chunk),
            "output_start_sample": output_start,
            "output_end_sample": output_end,
            "incoming_crossfade_samples": overlap,
            "entry_gain_db": gain_db,
        }
        kept.append(decision)
        if target_samples is not None and output_end >= target_samples:
            break
    if not kept:
        raise ValueError("Plan produced no audio chunks")
    plan["decisions"] = kept
    return rendered[:output_end]


def render_from_plan(
    audio: np.ndarray,
    sample_rate: int,
    plan: dict[str, Any],
    *,
    analysis: dict[str, Any] | None = None,
    crossfade_ms: float = 10.0,
) -> np.ndarray:
    """Render an existing plan using fixed treatment on discontinuities only."""
    config = RenderConfig(boundary_mode="fixed", crossfade_ms=crossfade_ms)
    mutable = deepcopy(plan)
    return _render_plan(audio, sample_rate, mutable, analysis=analysis, config=config, target_samples=None)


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
    boundary_mode: BoundaryMode = "adaptive",
    minimum_crossfade_ms: float = 4.0,
    maximum_crossfade_ms: float = 30.0,
    cut_search_ms: float = 3.0,
    maximum_entry_gain_db: float = 3.0,
    traversal_config: TraversalConfig | None = None,
    allow_source_mismatch: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    analysis_errors = check_analysis(analysis)
    graph_errors = check_graph(graph, analysis)
    if analysis_errors or graph_errors:
        raise ValueError("Invalid linked artifacts: " + "; ".join([*analysis_errors, *graph_errors][:10]))
    config = RenderConfig(
        boundary_mode=boundary_mode,
        crossfade_ms=crossfade_ms,
        minimum_crossfade_ms=minimum_crossfade_ms,
        maximum_crossfade_ms=maximum_crossfade_ms,
        cut_search_ms=cut_search_ms,
        maximum_entry_gain_db=maximum_entry_gain_db,
    )
    config.validate()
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
    for _ in range(4):
        plan = make_plan(analysis, graph, planning_seconds, seed=seed, config=traversal_config)
        rendered = _render_plan(
            audio,
            sample_rate,
            plan,
            analysis=analysis,
            config=config,
            target_samples=target_samples,
        )
        deficit = target_samples - len(rendered)
        if deficit <= 0:
            break
        planning_seconds += deficit / sample_rate + 0.05
    if len(rendered) < target_samples:
        raise RuntimeError("Could not generate enough source decisions for the requested render duration")

    peak_before = float(np.max(np.abs(rendered)))
    safety_gain = min(1.0, config.peak_ceiling / max(peak_before, 1e-12))
    if safety_gain < 1.0:
        rendered = np.asarray(rendered * safety_gain, dtype=np.float32)
    safety_gain_db = float(20.0 * math.log10(max(safety_gain, 1e-12)))

    plan["traversal_duration"] = plan["actual_duration"]
    plan["stage"] = "rendered"
    plan["requested_duration"] = requested_seconds
    plan["rendered_duration"] = len(rendered) / sample_rate
    plan["input_audio"] = str(Path(input_audio).resolve())
    plan["created_utc"] = datetime.now(timezone.utc).isoformat()
    plan["render"] = {
        "renderer_version": "adaptive-boundary-v1",
        "config": asdict(config),
        "sample_rate": sample_rate,
        "channels": int(audio.shape[1]),
        "sample_count": len(rendered),
        "source_fingerprint_verified": bool(expected_fingerprint and actual_fingerprint == expected_fingerprint),
        "output_peak_before_safety_gain": peak_before,
        "safety_gain_db": safety_gain_db,
        "output_peak": float(np.max(np.abs(rendered))),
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
