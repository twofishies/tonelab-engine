"""Seeded graph traversal and edit-decision-list construction."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any
import numpy as np

from .schema import PLAN_SCHEMA_VERSION


@dataclass(slots=True)
class TraversalConfig:
    base_probability: float = 0.12
    probability_ramp: float = 0.07
    maximum_probability: float = 0.75
    recent_target_window: int = 16
    long_branch_preference: float = 0.20


def make_plan(
    analysis: dict[str, Any],
    graph: dict[str, Any],
    duration_seconds: float,
    *,
    seed: int = 42,
    config: TraversalConfig | None = None,
) -> dict[str, Any]:
    config = config or TraversalConfig()
    beats = analysis["beats"]
    if not beats:
        raise ValueError("Analysis contains no beats")
    jumps: dict[int, list[dict[str, Any]]] = {}
    for edge in graph["edges"]:
        if edge.get("type") == "jump":
            jumps.setdefault(int(edge["source"]), []).append(edge)
    rng = np.random.default_rng(seed)
    recent: deque[int] = deque(maxlen=config.recent_target_window)
    current = 0
    output_time = 0.0
    skipped_opportunities = 0
    decisions: list[dict[str, Any]] = []
    max_steps = max(1000, int(duration_seconds / max(0.02, min(float(beat["duration"]) for beat in beats))) * 2)
    while output_time < duration_seconds and len(decisions) < max_steps:
        beat = beats[current]
        beat_duration = min(float(beat["duration"]), duration_seconds - output_time)
        if beat_duration <= 0:
            break
        available = jumps.get(current, [])
        fresh = [edge for edge in available if int(edge["target"]) not in recent]
        if fresh:
            available = fresh
        probability = min(
            config.maximum_probability,
            config.base_probability + skipped_opportunities * config.probability_ramp,
        )
        forced = current >= len(beats) - 1
        take_jump = bool(available) and (forced or rng.random() < probability)
        next_beat = current + 1
        decision = "sequential"
        edge_score: float | None = None
        if take_jump:
            spans = np.array([abs(int(edge["target"]) - current) for edge in available], dtype=float)
            span_scale = spans / max(float(np.max(spans)), 1.0)
            weights = np.array([max(1e-6, float(edge["score"])) for edge in available])
            weights *= 1.0 + config.long_branch_preference * span_scale
            weights /= np.sum(weights)
            chosen = available[int(rng.choice(len(available), p=weights))]
            next_beat = int(chosen["target"])
            edge_score = float(chosen["score"])
            decision = "jump"
            recent.append(next_beat)
            skipped_opportunities = 0
        elif available:
            skipped_opportunities += 1
        if next_beat >= len(beats):
            next_beat = 0
            decision = "restart_fallback"
            skipped_opportunities = 0
        decisions.append(
            {
                "step": len(decisions),
                "beat_index": current,
                "source_start": float(beat["start"]),
                "source_duration": beat_duration,
                "output_start": output_time,
                "decision_after": decision,
                "next_beat": next_beat,
                "branch_probability": probability,
                "edge_score": edge_score,
            }
        )
        output_time += beat_duration
        current = next_beat
    return {
        "schema_version": PLAN_SCHEMA_VERSION,
        "artifact_type": "plan",
        "analysis_artifact_id": analysis.get("artifact_id"),
        "graph_artifact_id": graph.get("artifact_id"),
        "source_fingerprint": analysis.get("source_fingerprint"),
        "seed": seed,
        "requested_duration": duration_seconds,
        "actual_duration": output_time,
        "parameters": {
            "base_probability": config.base_probability,
            "probability_ramp": config.probability_ramp,
            "maximum_probability": config.maximum_probability,
            "recent_target_window": config.recent_target_window,
            "long_branch_preference": config.long_branch_preference,
        },
        "decisions": decisions,
    }
