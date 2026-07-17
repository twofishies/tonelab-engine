from __future__ import annotations

from tonelab.graph_builder import GraphConfig, build_graph
from tonelab.traversal import TraversalConfig, make_plan


def test_seeded_plan_is_deterministic(beat_analysis: dict[str, object]) -> None:
    graph = build_graph(beat_analysis, GraphConfig(threshold=1.0))
    first = make_plan(beat_analysis, graph, 20.0, seed=7)
    second = make_plan(beat_analysis, graph, 20.0, seed=7)
    assert first == second
    assert any(item["decision_after"] == "jump" for item in first["decisions"])
    assert first["actual_duration"] == 20.0


def test_branch_replaces_upcoming_match_instead_of_repeating_it(beat_analysis: dict[str, object]) -> None:
    graph = {
        "edges": [
            {
                "type": "jump",
                "source": 2,
                "matched_source": 3,
                "target": 7,
                "score": 1.0,
                "distance": 0.0,
                "temporal_distance_beats": 4,
                "components": {"meter_alignment": 1.0},
            }
        ]
    }
    plan = make_plan(
        beat_analysis,
        graph,
        2.0,
        seed=7,
        config=TraversalConfig(base_probability=1.0, probability_ramp=0.0, maximum_probability=1.0),
    )
    assert [decision["beat_index"] for decision in plan["decisions"][:4]] == [0, 1, 2, 7]
    assert plan["decisions"][2]["edge"]["matched_source"] == 3
