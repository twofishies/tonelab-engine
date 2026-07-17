"""Explicit, inspectable beat-distance model."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from math import log
from typing import Any
import numpy as np


@dataclass(frozen=True, slots=True)
class SimilarityWeights:
    chroma: float = 0.35
    timbre: float = 0.25
    loudness: float = 0.10
    duration: float = 0.10
    context: float = 0.15
    spectral: float = 0.05


@dataclass(frozen=True, slots=True)
class BoundaryWeights:
    loudness: float = 0.40
    spectral: float = 0.30
    transient: float = 0.20
    waveform: float = 0.10


@dataclass(frozen=True, slots=True)
class SimilarityConfig:
    whole_weights: SimilarityWeights = SimilarityWeights()
    boundary_weights: BoundaryWeights = BoundaryWeights()
    whole_mix: float = 0.80
    boundary_mix: float = 0.20
    meter_penalty: float = 0.35


@dataclass(slots=True)
class RobustStats:
    timbre_median: np.ndarray
    timbre_scale: np.ndarray
    context_timbre_median: np.ndarray
    context_timbre_scale: np.ndarray
    spectral_median: np.ndarray
    spectral_scale: np.ndarray
    loudness_median: float
    loudness_scale: float
    boundary_spectral_scale: np.ndarray
    boundary_loudness_scale: float
    boundary_transient_scale: float
    boundary_dc_scale: float
    boundary_zcr_scale: float
    boundary_edge_value_scale: float
    boundary_edge_slope_scale: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "timbre_median": self.timbre_median.tolist(),
            "timbre_scale": self.timbre_scale.tolist(),
            "context_timbre_median": self.context_timbre_median.tolist(),
            "context_timbre_scale": self.context_timbre_scale.tolist(),
            "spectral_median": self.spectral_median.tolist(),
            "spectral_scale": self.spectral_scale.tolist(),
            "loudness_median": self.loudness_median,
            "loudness_scale": self.loudness_scale,
            "boundary_spectral_scale": self.boundary_spectral_scale.tolist(),
            "boundary_loudness_scale": self.boundary_loudness_scale,
            "boundary_transient_scale": self.boundary_transient_scale,
            "boundary_dc_scale": self.boundary_dc_scale,
            "boundary_zcr_scale": self.boundary_zcr_scale,
            "boundary_edge_value_scale": self.boundary_edge_value_scale,
            "boundary_edge_slope_scale": self.boundary_edge_slope_scale,
        }


def _median_iqr(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    median = np.median(values, axis=0)
    scale = np.percentile(values, 75, axis=0) - np.percentile(values, 25, axis=0)
    scale = np.where(scale > 1e-6, scale, 1.0)
    return median, scale


def fit_stats(beats: list[dict[str, Any]]) -> RobustStats:
    timbre = np.array([beat["descriptor"]["timbre"] for beat in beats], dtype=float)
    context_timbre = np.array([beat["descriptor"]["context_timbre"] for beat in beats], dtype=float)
    spectral = np.array([beat["descriptor"]["spectral"] for beat in beats], dtype=float)
    loudness = np.array([beat["descriptor"]["loudness_db"] for beat in beats], dtype=float)
    timbre_median, timbre_scale = _median_iqr(timbre)
    context_median, context_scale = _median_iqr(context_timbre)
    spectral_median, spectral_scale = _median_iqr(spectral)
    loudness_median_array, loudness_scale_array = _median_iqr(loudness[:, None])
    boundary_regions = [
        beat["descriptor"]["boundary"][side]
        for beat in beats
        if isinstance(beat.get("descriptor", {}).get("boundary"), dict)
        for side in ("entry", "exit")
    ]
    if boundary_regions:
        boundary_spectral = np.array([region["spectral"] for region in boundary_regions], dtype=float)
        _, boundary_spectral_scale = _median_iqr(boundary_spectral)

        def scalar_scale(key: str) -> float:
            _, scale = _median_iqr(np.array([[region[key]] for region in boundary_regions], dtype=float))
            return float(scale[0])

        boundary_loudness_scale = scalar_scale("loudness_db")
        boundary_transient_scale = scalar_scale("transient_strength")
        boundary_dc_scale = scalar_scale("dc_offset")
        boundary_zcr_scale = scalar_scale("zero_crossing_rate")
        boundary_edge_value_scale = scalar_scale("edge_value")
        boundary_edge_slope_scale = scalar_scale("edge_slope")
    else:
        boundary_spectral_scale = np.ones(4)
        boundary_loudness_scale = 1.0
        boundary_transient_scale = 1.0
        boundary_dc_scale = 1.0
        boundary_zcr_scale = 1.0
        boundary_edge_value_scale = 1.0
        boundary_edge_slope_scale = 1.0
    return RobustStats(
        timbre_median,
        timbre_scale,
        context_median,
        context_scale,
        spectral_median,
        spectral_scale,
        float(loudness_median_array[0]),
        float(loudness_scale_array[0]),
        boundary_spectral_scale,
        boundary_loudness_scale,
        boundary_transient_scale,
        boundary_dc_scale,
        boundary_zcr_scale,
        boundary_edge_value_scale,
        boundary_edge_slope_scale,
    )


def cosine_distance(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 1e-12:
        return 0.0 if np.linalg.norm(left - right) <= 1e-12 else 1.0
    return float(np.clip(1.0 - np.dot(left, right) / denominator, 0.0, 1.0))


def _robust_vector_distance(left: np.ndarray, right: np.ndarray, scale: np.ndarray) -> float:
    difference = (left - right) / scale
    return float(np.clip(np.sqrt(np.mean(difference**2)) / 4.0, 0.0, 1.0))


def _robust_scalar_distance(left: float, right: float, scale: float) -> float:
    return float(np.clip(abs(left - right) / max(scale, 1e-6) / 4.0, 0.0, 1.0))


def boundary_distance_components(
    left: dict[str, Any],
    right: dict[str, Any],
    stats: RobustStats,
    weights: BoundaryWeights | None = None,
) -> dict[str, float] | None:
    """Compare source exit to target entry; the operation is directional."""
    left_boundary = left.get("descriptor", {}).get("boundary")
    right_boundary = right.get("descriptor", {}).get("boundary")
    if not isinstance(left_boundary, dict) or not isinstance(right_boundary, dict):
        return None
    source = left_boundary["exit"]
    target = right_boundary["entry"]
    loudness = _robust_scalar_distance(
        float(source["loudness_db"]), float(target["loudness_db"]), stats.boundary_loudness_scale
    )
    spectral = _robust_vector_distance(
        np.asarray(source["spectral"]), np.asarray(target["spectral"]), stats.boundary_spectral_scale
    )
    transient = _robust_scalar_distance(
        float(source["transient_strength"]),
        float(target["transient_strength"]),
        stats.boundary_transient_scale,
    )
    dc = _robust_scalar_distance(float(source["dc_offset"]), float(target["dc_offset"]), stats.boundary_dc_scale)
    zcr = _robust_scalar_distance(
        float(source["zero_crossing_rate"]), float(target["zero_crossing_rate"]), stats.boundary_zcr_scale
    )
    edge_value = _robust_scalar_distance(
        float(source["edge_value"]), float(target["edge_value"]), stats.boundary_edge_value_scale
    )
    edge_slope = _robust_scalar_distance(
        float(source["edge_slope"]), float(target["edge_slope"]), stats.boundary_edge_slope_scale
    )
    waveform_risk = 0.25 * (dc + zcr + edge_value + edge_slope)
    weights = weights or BoundaryWeights()
    total = (
        weights.loudness * loudness
        + weights.spectral * spectral
        + weights.transient * transient
        + weights.waveform * waveform_risk
    )
    return {
        "boundary": float(total),
        "boundary_loudness": loudness,
        "boundary_spectral": spectral,
        "boundary_transient": transient,
        "boundary_waveform_risk": waveform_risk,
        "boundary_dc": dc,
        "boundary_zcr": zcr,
        "boundary_edge_value": edge_value,
        "boundary_edge_slope": edge_slope,
        "boundary_fallback": 0.0,
    }


def distance_components(
    left: dict[str, Any],
    right: dict[str, Any],
    stats: RobustStats,
    *,
    allow_meter_mismatch: bool = False,
    meter_alignment_strength: float = 1.0,
    transition_left: dict[str, Any] | None = None,
    config: SimilarityConfig | None = None,
) -> dict[str, float]:
    config = config or SimilarityConfig()
    if not 0.0 <= meter_alignment_strength <= 1.0:
        raise ValueError("meter_alignment_strength must be between 0 and 1")
    left_descriptor = left["descriptor"]
    right_descriptor = right["descriptor"]
    meter_mismatch = int(left["beat_in_bar"]) != int(right["beat_in_bar"])
    if meter_mismatch and not allow_meter_mismatch and meter_alignment_strength >= 1.0:
        return {"total": float("inf")}
    chroma = cosine_distance(np.asarray(left_descriptor["pitches"]), np.asarray(right_descriptor["pitches"]))
    timbre = _robust_vector_distance(
        np.asarray(left_descriptor["timbre"]), np.asarray(right_descriptor["timbre"]), stats.timbre_scale
    )
    loudness = float(
        np.clip(
            abs(float(left_descriptor["loudness_db"]) - float(right_descriptor["loudness_db"]))
            / stats.loudness_scale
            / 4.0,
            0.0,
            1.0,
        )
    )
    ratio = max(float(left["duration"]), 1e-6) / max(float(right["duration"]), 1e-6)
    duration = float(np.clip(abs(log(ratio)) / log(1.5), 0.0, 1.0))
    context_chroma = cosine_distance(
        np.asarray(left_descriptor["context_chroma"]), np.asarray(right_descriptor["context_chroma"])
    )
    context_timbre = _robust_vector_distance(
        np.asarray(left_descriptor["context_timbre"]),
        np.asarray(right_descriptor["context_timbre"]),
        stats.context_timbre_scale,
    )
    context = 0.5 * (context_chroma + context_timbre)
    spectral = _robust_vector_distance(
        np.asarray(left_descriptor["spectral"]), np.asarray(right_descriptor["spectral"]), stats.spectral_scale
    )
    meter_penalty = config.meter_penalty * meter_alignment_strength if meter_mismatch else 0.0
    weights = config.whole_weights
    whole = (
        weights.chroma * chroma
        + weights.timbre * timbre
        + weights.loudness * loudness
        + weights.duration * duration
        + weights.context * context
        + weights.spectral * spectral
        + meter_penalty
    )
    boundary = boundary_distance_components(transition_left or left, right, stats, config.boundary_weights)
    if boundary is None:
        boundary = {
            "boundary": float(whole),
            "boundary_loudness": 0.0,
            "boundary_spectral": 0.0,
            "boundary_transient": 0.0,
            "boundary_waveform_risk": 0.0,
            "boundary_dc": 0.0,
            "boundary_zcr": 0.0,
            "boundary_edge_value": 0.0,
            "boundary_edge_slope": 0.0,
            "boundary_fallback": 1.0,
        }
    total = config.whole_mix * whole + config.boundary_mix * boundary["boundary"]
    return {
        "total": float(total),
        "whole": float(whole),
        "chroma": chroma,
        "timbre": timbre,
        "loudness": loudness,
        "duration": duration,
        "context": context,
        "spectral": spectral,
        "meter_penalty": meter_penalty,
        "meter_alignment": 0.0 if meter_mismatch else 1.0,
        **boundary,
    }


def formula_metadata(config: SimilarityConfig | None = None) -> dict[str, Any]:
    config = config or SimilarityConfig()
    weights = config.whole_weights
    boundary = config.boundary_weights
    return {
        "weights": asdict(weights),
        "boundary_weights": asdict(boundary),
        "mix_weights": {"whole": config.whole_mix, "boundary": config.boundary_mix},
        "whole_formula": f"{weights.chroma:g}*chroma + {weights.timbre:g}*timbre + {weights.loudness:g}*loudness + {weights.duration:g}*duration + {weights.context:g}*context + {weights.spectral:g}*spectral + meter_penalty",
        "boundary_formula": f"{boundary.loudness:g}*boundary_loudness + {boundary.spectral:g}*boundary_spectral + {boundary.transient:g}*boundary_transient + {boundary.waveform:g}*boundary_waveform_risk",
        "formula": f"{config.whole_mix:g}*whole + {config.boundary_mix:g}*boundary",
        "boundary_window_seconds": 0.08,
        "boundary_direction": "source exit -> target entry",
        "legacy_fallback": "when boundary-v1 is absent, boundary=whole so total remains the legacy whole-beat distance",
        "normalisation": "per-track median/IQR; robust-vector RMS clipped at 4 IQR",
        "chroma": "cosine distance",
        "duration": "abs(log(duration ratio))/log(1.5), clipped to 1",
        "meter_penalty": config.meter_penalty,
    }


def compare_beats(
    analysis: dict[str, Any],
    source: int,
    target: int,
    *,
    allow_meter_mismatch: bool = False,
    meter_alignment_strength: float = 1.0,
) -> dict[str, Any]:
    from .schema import check_analysis

    errors = check_analysis(analysis)
    if errors:
        raise ValueError("Invalid analysis artifact: " + "; ".join(errors[:10]))
    beats = analysis["beats"]
    if source not in range(len(beats)) or target not in range(len(beats)):
        raise IndexError(f"Beat indices must be within 0..{len(beats) - 1}")
    stats = fit_stats(beats)
    components = distance_components(
        beats[source],
        beats[target],
        stats,
        allow_meter_mismatch=allow_meter_mismatch,
        meter_alignment_strength=meter_alignment_strength,
    )
    eligible = np.isfinite(components["total"])
    if not eligible:
        components = {"total": None, "ineligible_reason": "meter_position_mismatch"}
    return {
        "analysis_artifact_id": analysis.get("artifact_id"),
        "source": {
            "index": source,
            "start": beats[source]["start"],
            "bar_index": beats[source]["bar_index"],
            "beat_in_bar": beats[source]["beat_in_bar"],
        },
        "target": {
            "index": target,
            "start": beats[target]["start"],
            "bar_index": beats[target]["bar_index"],
            "beat_in_bar": beats[target]["beat_in_bar"],
        },
        "components": components,
        "eligible": bool(eligible),
        "formula": formula_metadata(),
    }


def pairwise_distance_matrix(beats: list[dict[str, Any]], stats: RobustStats | None = None) -> np.ndarray:
    stats = stats or fit_stats(beats)
    size = len(beats)
    matrix = np.zeros((size, size), dtype=float)
    for left in range(size):
        for right in range(left + 1, size):
            value = distance_components(beats[left], beats[right], stats, allow_meter_mismatch=True)["total"]
            matrix[left, right] = matrix[right, left] = value
    return matrix
