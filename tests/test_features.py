from __future__ import annotations

import numpy as np

from tonelab.features import aggregate_interval, extract_frame_features


def test_frame_and_interval_features_are_finite() -> None:
    sample_rate = 22_050
    time = np.arange(sample_rate * 2) / sample_rate
    audio = (0.2 * np.sin(2 * np.pi * 440.0 * time)).astype(np.float32)
    frames = extract_frame_features(audio, sample_rate)
    descriptor = aggregate_interval(frames, 0.25, 0.5)
    assert len(descriptor["pitches"]) == 12
    assert len(descriptor["timbre"]) == 13
    assert len(descriptor["spectral"]) == 4
    assert np.isfinite(np.asarray(descriptor["pitches"])).all()
    assert abs(sum(descriptor["pitches"]) - 1.0) < 1e-6

