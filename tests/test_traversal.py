from __future__ import annotations

from tonelab.graph_builder import GraphConfig, build_graph
from tonelab.traversal import make_plan


def test_seeded_plan_is_deterministic(beat_analysis: dict[str, object]) -> None:
    graph = build_graph(beat_analysis, GraphConfig(threshold=1.0))
    first = make_plan(beat_analysis, graph, 20.0, seed=7)
    second = make_plan(beat_analysis, graph, 20.0, seed=7)
    assert first == second
    assert any(item["decision_after"] == "jump" for item in first["decisions"])
    assert first["actual_duration"] == 20.0

