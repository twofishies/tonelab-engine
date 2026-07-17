from __future__ import annotations

from pathlib import Path

import tonelab.benchmark as benchmark_module
from tonelab.benchmark import BenchmarkConfig, graph_quality_gates, run_benchmark, summarize_listening
from tonelab.schema import write_json


def _analysis() -> dict[str, object]:
    beats = [
        {"index": index, "start": index * 0.5, "duration": 0.5, "confidence": 0.9, "beat_in_bar": index % 4}
        for index in range(32)
    ]
    return {
        "artifact_id": "analysis-id",
        "source_fingerprint": {"algorithm": "test", "value": "fingerprint"},
        "track": {
            "duration": 16.0,
            "tempo": 120.0,
            "tempo_confidence": 0.9,
            "meter": 4,
            "meter_confidence": 0.8,
        },
        "beats": beats,
        "warnings": [],
    }


def _graph() -> dict[str, object]:
    jumps = [
        {"type": "jump", "source": source, "target": (source + 16) % 32, "score": 0.9, "distance": 0.1}
        for source in range(32)
    ]
    return {
        "artifact_id": "graph-id",
        "edges": jumps,
        "parameters": {"target_suppression_radius": 2},
        "warnings": [],
    }


def test_balanced_graph_gates_measure_real_requirements() -> None:
    result = graph_quality_gates(_analysis(), _graph())
    assert result["passed"] is True
    assert result["measurements"]["branches_per_beat"] == 1.0
    assert result["measurements"]["median_span_beats"] == 16.0
    assert result["measurements"]["reverse_edges"] == 16


def test_graph_gate_counts_exactly_two_bar_jumps_as_local() -> None:
    graph = _graph()
    graph["edges"] = [
        {"type": "jump", "source": source, "target": source + 8, "score": 0.9, "distance": 0.1}
        for source in range(24)
    ]
    result = graph_quality_gates(_analysis(), graph)
    assert result["measurements"]["within_two_bars_fraction"] == 1.0
    assert result["checks"]["within_two_bars_below_35_percent"] is False


def test_listening_summary_keeps_human_and_paired_gate_pending() -> None:
    items = [
        {
            "timing": 4,
            "harmonic_continuity": 4,
            "timbral_continuity": 4,
            "loudness_continuity": 4,
            "vocal_phrase_damage": 3,
            "overall": 4,
        }
        for _ in range(10)
    ]
    result = summarize_listening([("track", {"items": items})])
    assert result["scored_items"] == 10
    assert result["median_overall"] == 4.0
    assert result["gates"]["median_overall_at_least_3_5"] is True
    assert result["gates"]["boundary_ties_or_improves_70_percent"] is None
    assert result["status"] == "pending"


def test_listening_summary_decodes_blinded_paired_preferences() -> None:
    manifest = {
        "items": [
            {"pair_id": "one", "blind_assignment": {"a": "whole", "b": "boundary"}},
            {"pair_id": "two", "blind_assignment": {"a": "boundary", "b": "whole"}},
        ]
    }
    ratings = {
        "items": [
            {"pair_id": "one", "preferred": "b"},
            {"pair_id": "two", "preferred": "tie"},
        ]
    }
    result = summarize_listening([], [("track", manifest, ratings)])
    assert result["paired"]["boundary_tie_or_win_fraction"] == 1.0
    assert result["gates"]["boundary_ties_or_improves_70_percent"] is True
    assert result["status"] == "pending"


def test_benchmark_checkpoints_and_resumes_completed_artifacts(tmp_path: Path, monkeypatch) -> None:
    source_dir = tmp_path / "samples"
    source_dir.mkdir()
    (source_dir / "one.wav").write_bytes(b"fixture")
    output = tmp_path / "benchmark"
    analysis = _analysis()
    graph = _graph()

    def fake_analyze(source: Path, path: Path, **kwargs) -> dict[str, object]:
        write_json(path, analysis)
        return analysis

    def fake_graph(analysis_path: Path, path: Path, config) -> dict[str, object]:
        write_json(path, graph)
        return graph

    monkeypatch.setattr(benchmark_module, "analyze_to_file", fake_analyze)
    monkeypatch.setattr(benchmark_module, "build_graph_file", fake_graph)
    monkeypatch.setattr(benchmark_module, "check_analysis", lambda value: [])
    monkeypatch.setattr(benchmark_module, "check_graph", lambda value, linked: [])
    config = BenchmarkConfig(
        include_diagnostics=False,
        include_auditions=False,
        include_mixes=False,
        include_reliability_render=False,
    )
    first = run_benchmark(source_dir, output, config=config)
    assert first["summary"] == {
        "tracks_total": 1,
        "tracks_complete": 1,
        "tracks_failed": 0,
        "graph_gates_passed": 1,
    }
    assert (output / "manifest.json").is_file()
    assert (output / "report.md").is_file()

    monkeypatch.setattr(benchmark_module, "analyze_to_file", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("reran analysis")))
    monkeypatch.setattr(benchmark_module, "build_graph_file", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("reran graph")))
    second = run_benchmark(source_dir, output, config=config, resume=True)
    assert second["tracks"][0]["stages"]["analysis"]["status"] == "reused"
    assert second["tracks"][0]["stages"]["analysis"]["reused"] is True
    assert "seconds" in second["tracks"][0]["stages"]["analysis"]
    assert second["tracks"][0]["stages"]["graph"]["status"] == "reused"


def test_benchmark_records_failure_and_still_writes_report(tmp_path: Path, monkeypatch) -> None:
    source_dir = tmp_path / "samples"
    source_dir.mkdir()
    (source_dir / "broken.wav").write_bytes(b"broken")
    monkeypatch.setattr(benchmark_module, "analyze_to_file", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("decode failed")))
    config = BenchmarkConfig(
        include_diagnostics=False,
        include_auditions=False,
        include_mixes=False,
        include_reliability_render=False,
    )
    result = run_benchmark(source_dir, tmp_path / "out", config=config)
    assert result["summary"]["tracks_failed"] == 1
    assert result["tracks"][0]["status"] == "failed"
    assert "decode failed" in result["tracks"][0]["error"]
    assert (tmp_path / "out" / "report.md").is_file()
