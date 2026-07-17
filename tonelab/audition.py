"""Render reproducible context clips for selected graph transitions."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
import numpy as np

from .audio import audio_fingerprint, load_audio, write_audio
from .graph_builder import GraphConfig, build_graph
from .schema import check_analysis, check_graph, finalize_artifact, write_json
from .similarity import BoundaryWeights, SimilarityConfig, SimilarityWeights
from .traversal import PortableRng


def _crossfade(left: np.ndarray, right: np.ndarray, samples: int) -> tuple[np.ndarray, int]:
    overlap = min(max(0, samples), len(left), len(right))
    if overlap == 0:
        return np.concatenate((left, right), axis=0), 0
    phase = np.linspace(0.0, np.pi / 2.0, overlap, endpoint=True)
    fade_out = np.cos(phase)[:, None]
    fade_in = np.sin(phase)[:, None]
    joined = left[-overlap:] * fade_out + right[:overlap] * fade_in
    return np.concatenate((left[:-overlap], joined, right[overlap:]), axis=0), overlap


def _jump_edges(graph: dict[str, Any]) -> list[dict[str, Any]]:
    return [edge for edge in graph["edges"] if edge.get("type") == "jump"]


def select_audition_edges(
    graph: dict[str, Any],
    *,
    explicit: Iterable[tuple[int, int]] = (),
    best: int = 0,
    median: int = 0,
    worst: int = 0,
) -> list[tuple[str, dict[str, Any]]]:
    jumps = _jump_edges(graph)
    if not jumps:
        raise ValueError("Graph contains no jump edges to audition")
    by_pair = {(int(edge["source"]), int(edge["target"])): edge for edge in jumps}
    selected: list[tuple[str, dict[str, Any]]] = []
    used: set[tuple[int, int]] = set()

    def add(category: str, edges: Iterable[dict[str, Any]], count: int | None = None) -> None:
        added = 0
        for edge in edges:
            pair = (int(edge["source"]), int(edge["target"]))
            if pair in used:
                continue
            selected.append((category, edge))
            used.add(pair)
            added += 1
            if count is not None and added >= count:
                break

    for pair in explicit:
        if pair not in by_pair:
            raise ValueError(f"Jump edge {pair[0]}:{pair[1]} is not present in the graph")
        add("selected", [by_pair[pair]])
    ranked = sorted(jumps, key=lambda edge: (float(edge["distance"]), int(edge["source"]), int(edge["target"])))
    if best > 0:
        add("best", ranked, best)
    if median > 0:
        median_distance = float(np.median([float(edge["distance"]) for edge in jumps]))
        middle = sorted(
            jumps,
            key=lambda edge: (
                abs(float(edge["distance"]) - median_distance),
                int(edge["source"]),
                int(edge["target"]),
            ),
        )
        add("median", middle, median)
    if worst > 0:
        add("worst", reversed(ranked), worst)
    if not selected:
        raise ValueError("Select at least one edge or request --best, --median, or --worst auditions")
    return selected


def _slice_for_beats(
    audio: np.ndarray,
    sample_rate: int,
    beats: list[dict[str, Any]],
    first: int,
    last: int,
) -> tuple[np.ndarray, int, int]:
    start = int(round(float(beats[first]["start"]) * sample_rate))
    final = beats[last]
    end = int(round((float(final["start"]) + float(final["duration"])) * sample_rate))
    end = min(len(audio), max(start + 1, end))
    return audio[start:end], start, end


def _render_edge_context(
    audio: np.ndarray,
    sample_rate: int,
    beats: list[dict[str, Any]],
    source: int,
    target: int,
    context_beats: int,
    crossfade_ms: float,
) -> tuple[np.ndarray, dict[str, int], dict[str, int], int]:
    source_first = max(0, source - context_beats + 1)
    target_last = min(len(beats) - 1, target + context_beats - 1)
    left, left_start, left_end = _slice_for_beats(audio, sample_rate, beats, source_first, source)
    right, right_start, right_end = _slice_for_beats(audio, sample_rate, beats, target, target_last)
    clip, overlap = _crossfade(left, right, int(round(crossfade_ms * sample_rate / 1000.0)))
    return (
        clip,
        {"first_beat": source_first, "last_beat": source, "start_sample": left_start, "end_sample": left_end},
        {"first_beat": target, "last_beat": target_last, "start_sample": right_start, "end_sample": right_end},
        overlap,
    )


def create_auditions(
    input_audio: str | Path,
    analysis: dict[str, Any],
    graph: dict[str, Any],
    output_dir: str | Path,
    *,
    explicit: Iterable[tuple[int, int]] = (),
    best: int = 0,
    median: int = 0,
    worst: int = 0,
    context_beats: int = 2,
    crossfade_ms: float = 10.0,
    allow_source_mismatch: bool = False,
) -> dict[str, Any]:
    errors = [*check_analysis(analysis), *check_graph(graph, analysis)]
    if errors:
        raise ValueError("Invalid linked artifacts: " + "; ".join(errors[:10]))
    if context_beats < 1:
        raise ValueError("context_beats must be at least 1")
    audio, sample_rate = load_audio(input_audio, always_2d=True)
    actual_fingerprint = audio_fingerprint(audio, sample_rate)
    expected_fingerprint = analysis.get("source_fingerprint")
    verified = bool(expected_fingerprint and actual_fingerprint == expected_fingerprint)
    if expected_fingerprint and not verified and not allow_source_mismatch:
        raise ValueError(
            "Input audio fingerprint does not match the analysis artifact. "
            "Use --allow-source-mismatch only when this is intentional."
        )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    selected = select_audition_edges(
        graph,
        explicit=explicit,
        best=best,
        median=median,
        worst=worst,
    )
    beats = analysis["beats"]
    manifest_items: list[dict[str, Any]] = []
    for ordinal, (category, edge) in enumerate(selected, start=1):
        source = int(edge["source"])
        target = int(edge["target"])
        clip, source_context, target_context, overlap = _render_edge_context(
            audio, sample_rate, beats, source, target, context_beats, crossfade_ms
        )
        filename = f"{category}-{ordinal:03d}-{source:05d}-to-{target:05d}.wav"
        write_audio(output / filename, clip, sample_rate)
        manifest_items.append(
            {
                "category": category,
                "source": source,
                "target": target,
                "distance": float(edge["distance"]),
                "score": float(edge["score"]),
                "components": edge.get("components", {}),
                "file": filename,
                "source_context": source_context,
                "target_context": target_context,
                "crossfade_samples": overlap,
                "output_samples": len(clip),
            }
        )
    manifest: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_artifact_id": analysis.get("artifact_id"),
        "graph_artifact_id": graph.get("artifact_id"),
        "source_fingerprint": analysis.get("source_fingerprint"),
        "input_audio": str(Path(input_audio).resolve()),
        "parameters": {
            "context_beats": context_beats,
            "crossfade_ms": crossfade_ms,
            "source_fingerprint_verified": verified,
        },
        "ratings_template": "ratings-template.json",
        "items": manifest_items,
    }
    finalize_artifact(manifest, "audition_manifest", "1.0.0")
    write_json(output / "manifest.json", manifest)
    ratings = {
        "audition_manifest_id": manifest["artifact_id"],
        "scale": {"minimum": 1, "maximum": 5, "meaning": "1=unusable, 5=transparent"},
        "items": [
            {
                "source": item["source"],
                "target": item["target"],
                "file": item["file"],
                "timing": None,
                "harmonic_continuity": None,
                "timbral_continuity": None,
                "loudness_continuity": None,
                "vocal_phrase_damage": None,
                "overall": None,
                "notes": "",
            }
            for item in manifest_items
        ],
    }
    write_json(output / "ratings-template.json", ratings)
    return manifest


def _whole_beat_baseline_graph(analysis: dict[str, Any], graph: dict[str, Any]) -> dict[str, Any]:
    similarity = graph.get("similarity", {})
    weights = SimilarityWeights(**similarity.get("weights", {}))
    boundary_weights = BoundaryWeights(**similarity.get("boundary_weights", {}))
    parameters = graph.get("parameters", {})
    return build_graph(
        analysis,
        GraphConfig(
            threshold=1.0,
            target_branches=float(parameters.get("target_branches", 1.2)),
            min_separation=int(parameters.get("min_separation", 8)),
            max_branches_per_beat=int(parameters.get("max_branches_per_beat", 4)),
            target_suppression_radius=int(parameters.get("target_suppression_radius", 2)),
            reverse_only=bool(parameters.get("reverse_only", False)),
            allow_meter_mismatch=bool(parameters.get("allow_meter_mismatch", False)),
            meter_alignment_strength=float(parameters.get("meter_alignment_strength", 1.0)),
            similarity=SimilarityConfig(
                whole_weights=weights,
                boundary_weights=boundary_weights,
                whole_mix=1.0,
                boundary_mix=0.0,
                meter_penalty=float(similarity.get("meter_penalty", 0.35)),
            ),
            profile={"name": "whole-beat-baseline", "schema_version": 1},
        ),
    )


def create_paired_auditions(
    input_audio: str | Path,
    analysis: dict[str, Any],
    graph: dict[str, Any],
    output_dir: str | Path,
    *,
    best: int = 5,
    median: int = 5,
    worst: int = 5,
    context_beats: int = 2,
    crossfade_ms: float = 10.0,
    blind_seed: int = 2026,
    allow_source_mismatch: bool = False,
) -> dict[str, Any]:
    """Create blinded boundary-metric versus whole-beat candidate pairs."""
    errors = [*check_analysis(analysis), *check_graph(graph, analysis)]
    if errors:
        raise ValueError("Invalid linked artifacts: " + "; ".join(errors[:10]))
    if context_beats < 1:
        raise ValueError("context_beats must be at least 1")
    audio, sample_rate = load_audio(input_audio, always_2d=True)
    actual_fingerprint = audio_fingerprint(audio, sample_rate)
    expected_fingerprint = analysis.get("source_fingerprint")
    verified = bool(expected_fingerprint and actual_fingerprint == expected_fingerprint)
    if expected_fingerprint and not verified and not allow_source_mismatch:
        raise ValueError("Input audio fingerprint does not match the analysis artifact")
    baseline = _whole_beat_baseline_graph(analysis, graph)
    baseline_by_source: dict[int, list[dict[str, Any]]] = {}
    for edge in _jump_edges(baseline):
        baseline_by_source.setdefault(int(edge["source"]), []).append(edge)
    for edges in baseline_by_source.values():
        edges.sort(key=lambda edge: (float(edge["distance"]), int(edge["target"])))
    selected = select_audition_edges(graph, best=best, median=median, worst=worst)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rng = PortableRng(blind_seed)
    items: list[dict[str, Any]] = []
    beats = analysis["beats"]
    for ordinal, (category, boundary_edge) in enumerate(selected, start=1):
        source = int(boundary_edge["source"])
        alternatives = baseline_by_source.get(source, [])
        if not alternatives:
            continue
        differing = [edge for edge in alternatives if int(edge["target"]) != int(boundary_edge["target"])]
        whole_edge = (differing or alternatives)[0]
        candidates = {"boundary": boundary_edge, "whole": whole_edge}
        assignment = ("boundary", "whole") if rng.random() < 0.5 else ("whole", "boundary")
        files: dict[str, str] = {}
        contexts: dict[str, Any] = {}
        for blind_label, method in zip(("a", "b"), assignment):
            edge = candidates[method]
            target = int(edge["target"])
            clip, source_context, target_context, overlap = _render_edge_context(
                audio, sample_rate, beats, source, target, context_beats, crossfade_ms
            )
            filename = f"pair-{ordinal:03d}-{blind_label}.wav"
            write_audio(output / filename, clip, sample_rate)
            files[blind_label] = filename
            contexts[blind_label] = {
                "method": method,
                "target": target,
                "source_context": source_context,
                "target_context": target_context,
                "crossfade_samples": overlap,
                "output_samples": len(clip),
            }
        items.append(
            {
                "pair_id": f"pair-{ordinal:03d}",
                "category": category,
                "source": source,
                "files": files,
                "blind_assignment": {"a": assignment[0], "b": assignment[1]},
                "candidates": {
                    "boundary": {
                        "target": int(boundary_edge["target"]),
                        "distance": float(boundary_edge["distance"]),
                        "components": boundary_edge.get("components", {}),
                    },
                    "whole": {
                        "target": int(whole_edge["target"]),
                        "distance": float(whole_edge["distance"]),
                        "components": whole_edge.get("components", {}),
                    },
                },
                "identical_target": int(boundary_edge["target"]) == int(whole_edge["target"]),
                "render": contexts,
            }
        )
    manifest: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_artifact_id": analysis.get("artifact_id"),
        "graph_artifact_id": graph.get("artifact_id"),
        "baseline_graph_artifact_id": baseline.get("artifact_id"),
        "source_fingerprint": analysis.get("source_fingerprint"),
        "parameters": {
            "context_beats": context_beats,
            "crossfade_ms": crossfade_ms,
            "blind_seed": blind_seed,
            "source_fingerprint_verified": verified,
            "comparison": "boundary-ranked candidate versus best eligible whole-beat-only candidate for the same source",
        },
        "ratings_template": "paired-ratings-template.json",
        "items": items,
    }
    finalize_artifact(manifest, "paired_audition_manifest", "1.1.0")
    write_json(output / "manifest.json", manifest)
    ratings = {
        "paired_audition_manifest_id": manifest["artifact_id"],
        "instructions": "Listen blind to A and B. Set preferred to a, b, or tie; do not inspect manifest assignments first.",
        "items": [
            {"pair_id": item["pair_id"], "file_a": item["files"]["a"], "file_b": item["files"]["b"], "preferred": None, "notes": ""}
            for item in items
        ],
    }
    write_json(output / "paired-ratings-template.json", ratings)
    return manifest
