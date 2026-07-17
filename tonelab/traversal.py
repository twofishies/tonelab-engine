"""Seeded graph traversal and edit-decision-list construction."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

from .schema import PLAN_SCHEMA_VERSION


@dataclass(slots=True)
class TraversalConfig:
    base_probability: float = 0.12
    probability_ramp: float = 0.07
    maximum_probability: float = 0.75
    recent_target_window: int = 16
    long_branch_preference: float = 0.20
    endless: bool = False
    endless_long_branch_preference: float = 1.0
    endless_lookback_beats: int = 48


class PortableRng:
    """Small cross-language RNG with exactly specified unsigned-32 behaviour."""

    generator_name = "tonelab.xorshift32-v1"

    def __init__(self, seed: int) -> None:
        self.state = (int(seed) ^ 0x9E3779B9) & 0xFFFFFFFF
        if self.state == 0:
            self.state = 0x6D2B79F5

    def next_u32(self) -> int:
        value = self.state
        value ^= (value << 13) & 0xFFFFFFFF
        value ^= value >> 17
        value ^= (value << 5) & 0xFFFFFFFF
        self.state = value & 0xFFFFFFFF
        return self.state

    def random(self) -> float:
        return self.next_u32() / 4_294_967_296.0

    def weighted_index(self, weights: list[float]) -> int:
        total = sum(weights)
        if total <= 0:
            raise ValueError("weights must have a positive sum")
        threshold = self.random() * total
        cumulative = 0.0
        for index, weight in enumerate(weights):
            cumulative += weight
            if threshold < cumulative:
                return index
        return len(weights) - 1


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
    rng = PortableRng(seed)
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
        endless_at_end = config.endless and current >= len(beats) - 1
        if endless_at_end and not available:
            lookback = min(config.endless_lookback_beats, current + 1)
            pool: list[dict[str, Any]] = []
            for nearby in range(current, current - lookback, -1):
                for edge in jumps.get(nearby, []):
                    if int(edge["target"]) < nearby and int(edge["target"]) not in recent:
                        pool.append(edge)
            if pool:
                available = pool
        probability = min(
            config.maximum_probability,
            config.base_probability + skipped_opportunities * config.probability_ramp,
        )
        forced = current >= len(beats) - 1
        take_jump = bool(available) and (forced or rng.random() < probability)
        next_beat = current + 1
        decision = "sequential"
        edge_score: float | None = None
        chosen_edge: dict[str, Any] = {
            "type": "sequential",
            "source": current,
            "target": next_beat,
            "score": 1.0,
        }
        if take_jump:
            spans = [
                abs(int(edge.get("temporal_distance_beats", int(edge["target"]) - current)))
                for edge in available
            ]
            maximum_span = max(max(spans), 1)
            branch_pref = (
                config.endless_long_branch_preference
                if endless_at_end
                else config.long_branch_preference
            )
            weights = [
                max(1e-6, float(edge["score"]))
                * (1.0 + branch_pref * span / maximum_span)
                for edge, span in zip(available, spans)
            ]
            chosen = available[rng.weighted_index(weights)]
            next_beat = int(chosen["target"])
            edge_score = float(chosen["score"])
            decision = "jump"
            chosen_edge = {
                key: chosen[key]
                for key in (
                    "type",
                    "source",
                    "matched_source",
                    "target",
                    "score",
                    "distance",
                    "temporal_distance_beats",
                    "components",
                )
                if key in chosen
            }
            recent.append(next_beat)
            skipped_opportunities = 0
        elif available:
            skipped_opportunities += 1
        if next_beat >= len(beats):
            next_beat = 0
            decision = "restart_fallback"
            chosen_edge = {
                "type": "restart_fallback",
                "source": current,
                "target": next_beat,
                "score": 0.0,
            }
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
                "edge": chosen_edge,
            }
        )
        output_time += beat_duration
        current = next_beat
    result = {
        "schema_version": PLAN_SCHEMA_VERSION,
        "artifact_type": "plan",
        "stage": "abstract",
        "plan_semantics_version": "beat-then-edge-v1",
        "plan_semantics": "Each decision plays beat_index, then follows edge to next_beat.",
        "random_generator": PortableRng.generator_name,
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
            "endless": config.endless,
            "endless_long_branch_preference": config.endless_long_branch_preference,
            "endless_lookback_beats": config.endless_lookback_beats,
        },
        "decisions": decisions,
    }
    if graph.get("profile") is not None:
        result["profile"] = graph["profile"]
    return result
