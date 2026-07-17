from __future__ import annotations

from copy import deepcopy
import pytest

from tonelab.graph_builder import GraphConfig, build_graph
from tonelab.similarity import distance_components, fit_stats


def test_distance_is_symmetric_and_meter_is_hard_constraint(beat_analysis: dict[str, object]) -> None:
    beats = beat_analysis["beats"]
    stats = fit_stats(beats)
    forward = distance_components(beats[0], beats[8], stats)["total"]
    backward = distance_components(beats[8], beats[0], stats)["total"]
    mismatch = distance_components(beats[0], beats[9], stats)["total"]
    assert forward == pytest.approx(backward)
    assert forward < 0.1
    assert mismatch == float("inf")


def test_graph_obeys_separation_caps_and_density(beat_analysis: dict[str, object]) -> None:
    config = GraphConfig(target_branches=1.0, min_separation=8, max_branches_per_beat=2)
    graph = build_graph(beat_analysis, config)
    jumps = [edge for edge in graph["edges"] if edge["type"] == "jump"]
    assert jumps
    assert all(abs(edge["target"] - edge["matched_source"]) >= 8 for edge in jumps)
    assert all(
        edge["matched_source"] == (edge["source"] + 1) % len(beat_analysis["beats"])
        for edge in jumps
    )
    for source in range(len(beat_analysis["beats"])):
        assert sum(edge["source"] == source for edge in jumps) <= 2
    assert graph["parameters"]["threshold_mode"] == "auto_density"


def test_default_graph_matches_bar_position_before_moving_branch_earlier(
    beat_analysis: dict[str, object],
) -> None:
    graph = build_graph(beat_analysis, GraphConfig(threshold=1.0))
    jumps = [edge for edge in graph["edges"] if edge["type"] == "jump"]
    beats = beat_analysis["beats"]
    assert jumps
    assert all(edge["matched_source"] == (edge["source"] + 1) % len(beats) for edge in jumps)
    assert all(
        beats[edge["matched_source"]]["beat_in_bar"] == beats[edge["target"]]["beat_in_bar"]
        for edge in jumps
    )


def test_meter_alignment_strength_penalises_but_can_allow_mismatch(
    beat_analysis: dict[str, object],
) -> None:
    left = deepcopy(beat_analysis["beats"][0])
    right = deepcopy(left)
    right["beat_in_bar"] = 1
    stats = fit_stats(beat_analysis["beats"])
    strict = distance_components(left, right, stats)
    preferred = distance_components(left, right, stats, meter_alignment_strength=0.5)
    ignored = distance_components(left, right, stats, meter_alignment_strength=0.0)
    assert strict["total"] == float("inf")
    assert preferred["meter_alignment"] == 0.0
    assert preferred["meter_penalty"] > 0.0
    assert preferred["total"] > ignored["total"]


def test_reverse_only_graph(beat_analysis: dict[str, object]) -> None:
    graph = build_graph(beat_analysis, GraphConfig(threshold=1.0, reverse_only=True))
    jumps = [edge for edge in graph["edges"] if edge["type"] == "jump"]
    assert jumps
    assert all(edge["target"] < edge["source"] for edge in jumps)


def test_boundary_distance_is_directional(beat_analysis: dict[str, object]) -> None:
    analysis = deepcopy(beat_analysis)

    def region(value: float) -> dict[str, object]:
        return {
            "window_start": 0.0,
            "window_duration": 0.08,
            "loudness_db": -20.0 + value,
            "spectral": [0.01 * value, 0.02 * value, 0.03 * value, 0.001 * value],
            "transient_strength": value / 4.0,
            "dc_offset": 0.001 * value,
            "zero_crossing_rate": 0.10 + 0.01 * value,
            "edge_value": 0.01 * value,
            "edge_slope": 0.002 * value,
        }

    for index, beat in enumerate(analysis["beats"]):
        value = float(index % 5)
        beat["descriptor"]["boundary"] = {
            "version": "boundary-v1",
            "configured_window_seconds": 0.08,
            "entry": region(value),
            "exit": region((value + 1.0) % 5.0),
        }
    analysis["beats"][0]["descriptor"]["boundary"]["entry"] = region(3.0)
    analysis["beats"][0]["descriptor"]["boundary"]["exit"] = region(0.0)
    analysis["beats"][8]["descriptor"]["boundary"]["entry"] = region(0.0)
    analysis["beats"][8]["descriptor"]["boundary"]["exit"] = region(1.0)
    stats = fit_stats(analysis["beats"])
    forward = distance_components(analysis["beats"][0], analysis["beats"][8], stats)
    backward = distance_components(analysis["beats"][8], analysis["beats"][0], stats)
    assert forward["boundary_fallback"] == 0.0
    assert forward["boundary"] < backward["boundary"]
    assert forward["total"] < backward["total"]
