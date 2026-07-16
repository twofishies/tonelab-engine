from __future__ import annotations

from copy import deepcopy
import numpy as np

from tonelab.audio import audio_fingerprint
from tonelab.schema import artifact_id_error, compute_artifact_id, finalize_artifact


def test_canonical_id_ignores_timestamp_and_local_track_names() -> None:
    first = {
        "schema_version": "1.1.0",
        "created_utc": "2026-01-01T00:00:00Z",
        "track": {"path": "C:/one/song.wav", "filename": "song.wav", "tempo": 120.0},
        "value": [1.0, 2.0],
    }
    second = deepcopy(first)
    second["created_utc"] = "2026-07-16T12:00:00Z"
    second["track"]["path"] = "/music/renamed.wav"
    second["track"]["filename"] = "renamed.wav"
    assert compute_artifact_id(first) == compute_artifact_id(second)


def test_artifact_id_detects_semantic_tampering() -> None:
    artifact = finalize_artifact({"value": [1, 2, 3]}, "analysis", "1.1.0")
    assert artifact_id_error(artifact) is None
    artifact["value"][1] = 99
    assert "mismatch" in (artifact_id_error(artifact) or "")


def test_decoded_pcm_fingerprint_is_content_sensitive() -> None:
    audio = np.zeros((100, 2), dtype=np.float32)
    same = audio.copy()
    changed = audio.copy()
    changed[50, 1] = 0.25
    assert audio_fingerprint(audio, 44_100) == audio_fingerprint(same, 44_100)
    assert audio_fingerprint(audio, 44_100) != audio_fingerprint(changed, 44_100)
