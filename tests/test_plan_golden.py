from __future__ import annotations

from pathlib import Path
import json

from tonelab.traversal import make_plan


def test_seeded_beat_then_edge_plan_matches_golden_fixture() -> None:
    beats = [
        {"index": index, "start": index * 0.5, "duration": 0.5}
        for index in range(8)
    ]
    analysis = {"beats": beats, "artifact_id": "analysis-golden", "source_fingerprint": {"value": "golden"}}
    sequential = [
        {"type": "sequential", "source": index, "target": index + 1, "score": 1.0}
        for index in range(7)
    ]
    jumps = [
        {"type": "jump", "source": 1, "target": 5, "score": 0.90, "distance": 0.10, "temporal_distance_beats": 4, "components": {}},
        {"type": "jump", "source": 3, "target": 0, "score": 0.80, "distance": 0.20, "temporal_distance_beats": -3, "components": {}},
        {"type": "jump", "source": 5, "target": 2, "score": 0.70, "distance": 0.30, "temporal_distance_beats": -3, "components": {}},
        {"type": "jump", "source": 7, "target": 0, "score": 0.95, "distance": 0.05, "temporal_distance_beats": -7, "components": {}},
    ]
    graph = {"edges": [*sequential, *jumps], "artifact_id": "graph-golden"}
    plan = make_plan(analysis, graph, 8.0, seed=7)
    actual = [
        {
            "beat_index": item["beat_index"],
            "decision_after": item["decision_after"],
            "next_beat": item["next_beat"],
            "edge_type": item["edge"]["type"],
        }
        for item in plan["decisions"]
    ]
    with (Path(__file__).parent / "golden" / "plan_seed_7.json").open(encoding="utf-8") as handle:
        expected = json.load(handle)
    assert actual == expected
