from __future__ import annotations

from pathlib import Path
import numpy as np
import soundfile as sf
import pytest

from tonelab.analyze import analyze_file
from tonelab.audition import create_auditions
from tonelab.graph_builder import GraphConfig, build_graph
from tonelab.render_remix import render_remix
from tonelab.schema import PLAN_SCHEMA_VERSION, check_analysis, check_graph, check_plan, finalize_artifact
from tonelab.traversal import make_plan


def _synthetic_music(path: Path) -> None:
    sample_rate = 22_050
    duration = 12.0
    time = np.arange(int(duration * sample_rate)) / sample_rate
    audio = 0.08 * np.sin(2.0 * np.pi * 220.0 * time)
    for beat in np.arange(0.0, duration, 0.5):
        start = int(beat * sample_rate)
        length = int(0.08 * sample_rate)
        pulse = 0.7 * np.exp(-np.linspace(0.0, 8.0, length)) * np.sin(2.0 * np.pi * 1000.0 * np.arange(length) / sample_rate)
        audio[start : start + length] += pulse
    sf.write(path, audio.astype(np.float32), sample_rate)


def test_complete_local_pipeline(tmp_path: Path) -> None:
    source = tmp_path / "source.wav"
    output = tmp_path / "remix.wav"
    plan_path = tmp_path / "plan.json"
    _synthetic_music(source)
    analysis = analyze_file(source)
    analysis_again = analyze_file(source)
    assert analysis_again["artifact_id"] == analysis["artifact_id"]
    graph = build_graph(analysis, GraphConfig(target_branches=0.5, min_separation=4))
    graph_again = build_graph(analysis, GraphConfig(target_branches=0.5, min_separation=4))
    assert graph_again["artifact_id"] == graph["artifact_id"]
    abstract_plan = make_plan(analysis, graph, 6.0, seed=42)
    abstract_plan["created_utc"] = "2026-07-16T00:00:00+00:00"
    finalize_artifact(abstract_plan, "plan", PLAN_SCHEMA_VERSION)
    assert abstract_plan["stage"] == "abstract"
    assert not check_plan(abstract_plan, analysis, graph)
    plan, rendered = render_remix(
        source,
        analysis,
        graph,
        minutes=0.1,
        seed=42,
        output_path=output,
        plan_path=plan_path,
    )
    assert not check_analysis(analysis)
    assert not check_graph(graph, analysis)
    assert not check_plan(plan, analysis, graph)
    assert output.exists() and plan_path.exists()
    assert len(analysis["beats"]) >= 16
    assert len(rendered) > 4 * 22_050
    assert plan["decisions"]
    assert len(rendered) == int(0.1 * 60.0 * 22_050)
    assert plan["render"]["source_fingerprint_verified"] is True
    assert plan["schema_version"] == "1.1.0"
    assert plan["stage"] == "rendered"
    assert plan["plan_semantics_version"] == "beat-then-edge-v1"
    assert plan["render"]["output_peak"] <= 0.999001
    assert plan["render"]["renderer_version"] == "adaptive-boundary-v1"
    for decision in plan["decisions"][:-1]:
        transition = decision["transition_render"]
        assert transition["target_beat"] == decision["next_beat"]
        if decision["decision_after"] == "sequential":
            assert transition["mode"] == "sample_contiguous"
            assert transition["crossfade_samples"] == 0
        else:
            assert 0 <= transition["crossfade_ms"] <= 30.0
            assert abs(transition["target_entry_gain_db"]) <= 3.0
            assert abs(transition["source_adjustment_samples"]) <= int(0.003 * 22_050) + 1
            assert abs(transition["target_adjustment_samples"]) <= int(0.003 * 22_050) + 1
    first_boundary = analysis["beats"][0]["descriptor"]["boundary"]
    assert first_boundary["version"] == "boundary-v1"
    assert len(first_boundary["entry"]["spectral"]) == 4

    auditions = create_auditions(source, analysis, graph, tmp_path / "auditions", best=1)
    assert len(auditions["items"]) == 1
    assert (tmp_path / "auditions" / auditions["items"][0]["file"]).exists()
    assert (tmp_path / "auditions" / "ratings-template.json").exists()

    other_source = tmp_path / "other.wav"
    other_audio = np.zeros((12 * 22_050, 1), dtype=np.float32)
    sf.write(other_source, other_audio, 22_050)
    with pytest.raises(ValueError, match="fingerprint"):
        render_remix(
            other_source,
            analysis,
            graph,
            minutes=0.02,
            seed=42,
            output_path=tmp_path / "mismatch.wav",
        )
