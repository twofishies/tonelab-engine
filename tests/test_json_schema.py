from __future__ import annotations

from pathlib import Path
import json
import jsonschema

from tonelab.graph_builder import GraphConfig, build_graph


def test_analysis_and_graph_match_published_schemas(beat_analysis: dict[str, object]) -> None:
    root = Path(__file__).parents[1]
    graph = build_graph(beat_analysis, GraphConfig(threshold=1.0))
    with (root / "schema" / "analysis.schema.json").open(encoding="utf-8") as handle:
        analysis_schema = json.load(handle)
    with (root / "schema" / "graph.schema.json").open(encoding="utf-8") as handle:
        graph_schema = json.load(handle)
    # The focused fixture intentionally omits real atom contents, but remains structurally valid.
    jsonschema.validate(beat_analysis, analysis_schema)
    jsonschema.validate(graph, graph_schema)

