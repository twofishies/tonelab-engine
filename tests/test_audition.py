from __future__ import annotations

from tonelab.audition import select_audition_edges
from tonelab.graph_builder import GraphConfig, build_graph


def test_selects_ranked_audition_sets_without_duplicates(beat_analysis: dict[str, object]) -> None:
    graph = build_graph(beat_analysis, GraphConfig(threshold=1.0, max_branches_per_beat=4))
    selected = select_audition_edges(graph, best=2, median=2, worst=2)
    pairs = [(edge["source"], edge["target"]) for _, edge in selected]
    assert len(pairs) == len(set(pairs))
    assert {category for category, _ in selected} == {"best", "median", "worst"}

