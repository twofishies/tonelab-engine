"""Candidate generation, density tuning, and jump graph serialisation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import platform
import numpy as np

from . import __version__
from .schema import GRAPH_SCHEMA_VERSION, check_analysis, finalize_artifact, read_json, write_json
from .similarity import (
    RHYTHM_COMPATIBILITY_VERSION,
    SimilarityConfig,
    distance_components,
    fit_stats,
    formula_metadata,
)


@dataclass(slots=True)
class GraphConfig:
    threshold: float | None = None
    target_branches: float = 1.2
    min_separation: int = 8
    max_branches_per_beat: int = 4
    target_suppression_radius: int = 2
    reverse_only: bool = False
    allow_meter_mismatch: bool = False
    meter_alignment_strength: float = 1.0
    cross_region_penalty: float = 0.15
    similarity: SimilarityConfig = field(default_factory=SimilarityConfig)
    profile: dict[str, Any] | None = None


def _candidate_edges(beats: list[dict[str, Any]], config: GraphConfig) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not 0.0 <= config.meter_alignment_strength <= 1.0:
        raise ValueError("meter_alignment_strength must be between 0 and 1")
    stats = fit_stats(beats)
    candidates: list[dict[str, Any]] = []
    # A candidate says "replace the upcoming matched beat with this target".
    # The playable edge therefore leaves the preceding beat, preserving the
    # beat-then-edge traversal contract without playing the match twice.
    for matched_source in range(len(beats)):
        source = (matched_source - 1) % len(beats)
        for target in range(len(beats)):
            separation = abs(matched_source - target)
            if separation < config.min_separation:
                continue
            if target == source:
                continue
            if config.reverse_only and target >= source:
                continue
            components = distance_components(
                beats[matched_source],
                beats[target],
                stats,
                allow_meter_mismatch=config.allow_meter_mismatch,
                meter_alignment_strength=config.meter_alignment_strength,
                cross_region_penalty=config.cross_region_penalty,
                transition_left=beats[source],
                config=config.similarity,
            )
            if not np.isfinite(components["total"]):
                continue
            candidates.append(
                {
                    "source": source,
                    "matched_source": matched_source,
                    "target": target,
                    "distance": components["total"],
                    "score": max(0.0, 1.0 - components["total"]),
                    "temporal_distance_beats": target - matched_source,
                    "components": {key: value for key, value in components.items() if key != "total"},
                }
            )
    return candidates, stats.to_dict()


def _select(candidates: list[dict[str, Any]], threshold: float, config: GraphConfig) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for edge in candidates:
        if float(edge["distance"]) <= threshold:
            grouped.setdefault(int(edge["source"]), []).append(edge)
    selected: list[dict[str, Any]] = []
    for source in sorted(grouped):
        accepted: list[dict[str, Any]] = []
        for edge in sorted(grouped[source], key=lambda item: (float(item["distance"]), -abs(int(item["temporal_distance_beats"])))):
            target = int(edge["target"])
            if any(abs(target - int(previous["target"])) <= config.target_suppression_radius for previous in accepted):
                continue
            accepted.append(edge)
            if len(accepted) >= config.max_branches_per_beat:
                break
        selected.extend(accepted)
    return selected


def _auto_threshold(candidates: list[dict[str, Any]], beat_count: int, config: GraphConfig) -> float:
    if not candidates:
        return 0.0
    distances = np.array([float(edge["distance"]) for edge in candidates])
    low, high = float(np.min(distances)), float(np.max(distances))
    target_count = config.target_branches * beat_count
    best = low
    best_error = float("inf")
    for _ in range(24):
        middle = (low + high) / 2.0
        count = len(_select(candidates, middle, config))
        error = abs(count - target_count)
        if error < best_error:
            best, best_error = middle, error
        if count < target_count:
            low = middle
        else:
            high = middle
    return best


def _jump_components(beat_count: int, jumps: list[dict[str, Any]]) -> int:
    parent = list(range(beat_count))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for edge in jumps:
        left, right = find(int(edge["source"])), find(int(edge["target"]))
        if left != right:
            parent[right] = left
    return len({find(index) for index in range(beat_count)})


def build_graph(analysis: dict[str, Any], config: GraphConfig | None = None) -> dict[str, Any]:
    analysis_errors = check_analysis(analysis)
    if analysis_errors:
        raise ValueError("Invalid analysis artifact: " + "; ".join(analysis_errors[:10]))
    config = config or GraphConfig()
    beats = analysis["beats"]
    candidates, normalisation = _candidate_edges(beats, config)
    threshold = config.threshold if config.threshold is not None else _auto_threshold(candidates, len(beats), config)
    jumps = _select(candidates, threshold, config)
    sequential = [
        {"source": index, "target": index + 1, "type": "sequential", "score": 1.0}
        for index in range(max(0, len(beats) - 1))
    ]
    jump_edges = [{**edge, "type": "jump"} for edge in jumps]
    by_beat = [
        {
            "index": index,
            "candidate_jumps": [
                {
                    key: edge[key]
                    for key in (
                        "matched_source",
                        "target",
                        "score",
                        "distance",
                        "temporal_distance_beats",
                        "components",
                    )
                }
                for edge in jump_edges
                if int(edge["source"]) == index
            ],
        }
        for index in range(len(beats))
    ]
    spans = [abs(int(edge["temporal_distance_beats"])) for edge in jump_edges]
    reverse_spans = [-int(edge["temporal_distance_beats"]) for edge in jump_edges if int(edge["temporal_distance_beats"]) < 0]
    short_count = sum(span < config.min_separation * 2 for span in spans)
    average = len(jump_edges) / max(1, len(beats))
    warnings: list[str] = []
    if average < 0.2:
        warnings.append("sparse_graph")
    if spans and short_count / len(spans) > 0.6:
        warnings.append("too_many_short_jumps")
    statistics = {
        "number_of_beats": len(beats),
        "number_of_branches": len(jump_edges),
        "average_branches_per_beat": average,
        "beats_with_branches": len({int(edge["source"]) for edge in jump_edges}),
        "jump_graph_components": _jump_components(len(beats), jump_edges),
        "longest_loop_estimate_beats": max(reverse_spans, default=0) + (1 if reverse_spans else 0),
        "branch_distance_beats": {
            "min": min(spans, default=0),
            "median": float(np.median(spans)) if spans else 0.0,
            "max": max(spans, default=0),
        },
        "short_jump_fraction": short_count / max(1, len(spans)),
    }
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "generator": {
            "name": "tonelab-engine",
            "version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "analysis_schema_version": analysis.get("schema_version"),
        "analysis_artifact_id": analysis.get("artifact_id"),
        "source_fingerprint": analysis.get("source_fingerprint"),
        "source_track": analysis.get("track", {}).get("filename"),
        "beat_count": len(beats),
        "parameters": {
            "threshold": threshold,
            "threshold_mode": "explicit" if config.threshold is not None else "auto_density",
            "target_branches": config.target_branches,
            "min_separation": config.min_separation,
            "max_branches_per_beat": config.max_branches_per_beat,
            "target_suppression_radius": config.target_suppression_radius,
            "reverse_only": config.reverse_only,
            "allow_meter_mismatch": config.allow_meter_mismatch,
            "meter_alignment_strength": config.meter_alignment_strength,
            "cross_region_penalty": config.cross_region_penalty,
            "rhythm_compatibility_version": RHYTHM_COMPATIBILITY_VERSION,
        },
        "jump_semantics_version": "branch-before-matched-beat-v1",
        "similarity": {**formula_metadata(config.similarity), "normalisation_statistics": normalisation},
        "beats": by_beat,
        "edges": [*sequential, *jump_edges],
        "statistics": statistics,
        "warnings": warnings,
    }
    if config.profile is not None:
        result["profile"] = config.profile
    if analysis.get("artifact_id") and analysis.get("source_fingerprint"):
        return finalize_artifact(result, "graph", GRAPH_SCHEMA_VERSION)
    # Legacy 1.0 analyses remain usable, but cannot provide fingerprint linkage.
    result["schema_version"] = "1.0.0"
    result.pop("analysis_artifact_id", None)
    result.pop("source_fingerprint", None)
    return result


def build_graph_file(analysis_path: str | Path, output_path: str | Path, config: GraphConfig | None = None) -> dict[str, Any]:
    result = build_graph(read_json(analysis_path), config)
    write_json(output_path, result)
    return result
