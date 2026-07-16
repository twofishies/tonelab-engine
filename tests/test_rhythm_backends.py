from __future__ import annotations

import numpy as np
import pytest
import sys
import types

from tonelab.features import extract_frame_features
from tonelab.rhythm import RhythmBackendUnavailable, analyze_rhythm, backend_available


def _pulse_audio(duration: float = 4.0, sample_rate: int = 22_050) -> np.ndarray:
    audio = np.zeros(int(duration * sample_rate), dtype=np.float32)
    for beat in np.arange(0.2, duration, 0.5):
        start = int(round(beat * sample_rate))
        length = min(600, len(audio) - start)
        audio[start : start + length] += 0.8 * np.exp(-np.linspace(0.0, 8.0, length))
    return audio


def test_exact_tempo_meter_and_downbeat_overrides() -> None:
    sample_rate = 22_050
    audio = _pulse_audio(sample_rate=sample_rate)
    frames = extract_frame_features(audio, sample_rate)
    result = analyze_rhythm(
        "unused.wav",
        audio,
        sample_rate,
        frames,
        len(audio) / sample_rate,
        backend="builtin",
        tempo=100.0,
        meter=3,
        first_downbeat=0.2,
    )
    assert np.diff(result.beat_times) == pytest.approx(0.6)
    assert result.beat_times[0] == pytest.approx(0.2)
    assert result.beat_in_bar[:6].tolist() == [0, 1, 2, 0, 1, 2]
    assert result.meter == 3
    assert result.tempo_confidence == 1.0
    assert result.meter_confidence == 1.0
    assert result.overrides["tempo"]["detected_bpm"] > 0


def test_missing_optional_backend_has_actionable_error() -> None:
    if backend_available("madmom"):
        pytest.skip("madmom is installed in this environment")
    sample_rate = 22_050
    audio = _pulse_audio(duration=2.0, sample_rate=sample_rate)
    frames = extract_frame_features(audio, sample_rate)
    with pytest.raises(RhythmBackendUnavailable, match="madmom"):
        analyze_rhythm(
            "unused.wav",
            audio,
            sample_rate,
            frames,
            len(audio) / sample_rate,
            backend="madmom",
        )


def test_madmom_adapter_maps_decoded_downbeats(monkeypatch: pytest.MonkeyPatch) -> None:
    downbeats = types.ModuleType("madmom.features.downbeats")

    class FakeRnn:
        def __call__(self, _path: str) -> np.ndarray:
            activations = np.full((300, 2), 0.2, dtype=float)
            activations[:, 0] = 0.8
            activations[20, 1] = 0.9
            return activations

    class FakeDbn:
        def __init__(self, *, beats_per_bar: list[int], fps: int) -> None:
            assert beats_per_bar == [3, 4]
            assert fps == 100

        def __call__(self, _activations: np.ndarray) -> np.ndarray:
            return np.array([[0.2, 1], [0.7, 2], [1.2, 3], [1.7, 4], [2.2, 1], [2.7, 2]], dtype=float)

    downbeats.RNNDownBeatProcessor = FakeRnn
    downbeats.DBNDownBeatTrackingProcessor = FakeDbn
    features_module = types.ModuleType("madmom.features")
    madmom_module = types.ModuleType("madmom")
    monkeypatch.setitem(sys.modules, "madmom", madmom_module)
    monkeypatch.setitem(sys.modules, "madmom.features", features_module)
    monkeypatch.setitem(sys.modules, "madmom.features.downbeats", downbeats)

    sample_rate = 22_050
    audio = _pulse_audio(duration=3.0, sample_rate=sample_rate)
    frames = extract_frame_features(audio, sample_rate)
    result = analyze_rhythm("fake.wav", audio, sample_rate, frames, 3.0, backend="madmom")
    assert result.backend == "madmom"
    assert result.meter == 4
    assert result.beat_in_bar.tolist() == [0, 1, 2, 3, 0, 1]
    assert result.bar_indices.tolist() == [0, 0, 0, 0, 1, 1]


def test_essentia_adapter_uses_multifeature_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    standard = types.ModuleType("essentia.standard")

    class FakeExtractor:
        def __init__(self, *, method: str) -> None:
            assert method == "multifeature"

        def __call__(self, audio: np.ndarray) -> tuple[float, np.ndarray, float, np.ndarray, np.ndarray]:
            assert len(audio) == 3 * 44_100
            ticks = np.arange(0.2, 3.0, 0.5)
            return 120.0, ticks, 3.0, np.array([120.0]), np.full(len(ticks) - 1, 0.5)

    standard.RhythmExtractor2013 = FakeExtractor
    essentia_module = types.ModuleType("essentia")
    monkeypatch.setitem(sys.modules, "essentia", essentia_module)
    monkeypatch.setitem(sys.modules, "essentia.standard", standard)

    sample_rate = 22_050
    audio = _pulse_audio(duration=3.0, sample_rate=sample_rate)
    frames = extract_frame_features(audio, sample_rate)
    result = analyze_rhythm("fake.wav", audio, sample_rate, frames, 3.0, backend="essentia")
    assert result.backend == "essentia"
    assert result.bpm == 120.0
    assert result.backend_metadata["required_sample_rate"] == 44_100
    assert len(result.beat_times) == 6
