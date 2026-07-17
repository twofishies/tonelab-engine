from __future__ import annotations

from pathlib import Path
from time import monotonic, sleep

from tonelab import serve
from tonelab.serve import AnalysisJobManager, safe_upload_name, static_root


def test_packaged_visualizer_contains_complete_entrypoint() -> None:
    root = static_root()
    for name in ("index.html", "styles.css", "app.js", "traversal.js"):
        assert (root / name).is_file(), name
    html = (root / "index.html").read_text(encoding="utf-8")
    assert "Choose an audio file" in html
    assert "analysis-file" not in html
    assert "./app.js" in html
    assert 'id="meter-alignment"' in html


def test_upload_name_preserves_mp3_extension_and_has_mime_fallback() -> None:
    assert safe_upload_name("My Song.mp3", "audio/mpeg") == "My Song.mp3"
    assert safe_upload_name("track.audio", "audio/mpeg") == "track.mp3"
    assert safe_upload_name("../../unsafe:track", "audio/mpeg") == "unsafe_track.mp3"


def test_background_job_analyzes_builds_graph_and_removes_upload(tmp_path: Path, monkeypatch) -> None:
    upload_directory = tmp_path / "upload"
    upload_directory.mkdir()
    upload_path = upload_directory / "track.wav"
    upload_path.write_bytes(b"audio")
    analysis = {"artifact_type": "analysis", "beats": [{"index": 0}]}
    graph = {"artifact_type": "graph", "edges": []}
    monkeypatch.setattr(serve, "analyze_file", lambda path: analysis if Path(path).name == "track.wav" else None)
    monkeypatch.setattr(serve, "build_graph", lambda value, config: graph if value is analysis else None)
    manager = AnalysisJobManager()
    try:
        job_id = manager.submit(upload_path, upload_directory, "track.wav")
        deadline = monotonic() + 3
        job = manager.get(job_id)
        while job and job["status"] not in ("complete", "error") and monotonic() < deadline:
            sleep(0.01)
            job = manager.get(job_id)
        assert job is not None
        assert job["status"] == "complete"
        assert job["message"] == "Ready to remix"
        assert job["result"] == {"analysis": analysis, "graph": graph}
        while upload_directory.exists() and monotonic() < deadline:
            sleep(0.01)
        assert not upload_directory.exists()
    finally:
        manager.shutdown()


def test_completed_job_can_rebuild_graph_with_meter_preference(tmp_path: Path, monkeypatch) -> None:
    upload_directory = tmp_path / "upload"
    upload_directory.mkdir()
    upload_path = upload_directory / "track.wav"
    upload_path.write_bytes(b"audio")
    analysis = {"artifact_type": "analysis", "beats": [{"index": 0}]}
    monkeypatch.setattr(serve, "analyze_file", lambda path: analysis)
    monkeypatch.setattr(
        serve,
        "build_graph",
        lambda value, config: {"strength": config.meter_alignment_strength},
    )
    manager = AnalysisJobManager()
    try:
        job_id = manager.submit(upload_path, upload_directory, "track.wav")
        deadline = monotonic() + 3
        job = manager.get(job_id)
        while job and job["status"] not in ("complete", "error") and monotonic() < deadline:
            sleep(0.01)
            job = manager.get(job_id)
        assert job is not None and job["status"] == "complete"
        assert manager.rebuild_graph(job_id, 0.35) == "accepted"
        job = manager.get(job_id)
        while job and job["status"] not in ("complete", "error") and monotonic() < deadline:
            sleep(0.01)
            job = manager.get(job_id)
        assert job is not None and job["status"] == "complete"
        assert job["result"]["graph"] == {"strength": 0.35}
    finally:
        manager.shutdown()
