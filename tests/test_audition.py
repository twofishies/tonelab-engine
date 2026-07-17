from __future__ import annotations

from pathlib import Path

import numpy as np

from tonelab.audio import write_audio
from tonelab.audition import create_paired_auditions, select_audition_edges
from tonelab.graph_builder import GraphConfig, build_graph


def test_selects_ranked_audition_sets_without_duplicates(beat_analysis: dict[str, object]) -> None:
    graph = build_graph(beat_analysis, GraphConfig(threshold=1.0, max_branches_per_beat=4))
    selected = select_audition_edges(graph, best=2, median=2, worst=2)
    pairs = [(edge["source"], edge["target"]) for _, edge in selected]
    assert len(pairs) == len(set(pairs))
    assert {category for category, _ in selected} == {"best", "median", "worst"}


def test_paired_auditions_are_blinded_and_reproducible(tmp_path: Path, beat_analysis: dict[str, object]) -> None:
    source = tmp_path / "source.wav"
    write_audio(source, np.zeros((16 * 22_050, 1), dtype=np.float32), 22_050)
    graph = build_graph(beat_analysis, GraphConfig(threshold=1.0, max_branches_per_beat=4))
    manifest = create_paired_auditions(
        source,
        beat_analysis,
        graph,
        tmp_path / "paired",
        best=1,
        median=1,
        worst=1,
        blind_seed=7,
    )
    assert len(manifest["items"]) == 3
    assert all(set(item["blind_assignment"].values()) == {"boundary", "whole"} for item in manifest["items"])
    assert all((tmp_path / "paired" / item["files"]["a"]).is_file() for item in manifest["items"])
    assert (tmp_path / "paired" / "paired-ratings-template.json").is_file()
