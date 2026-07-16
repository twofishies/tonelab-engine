from __future__ import annotations

import numpy as np

from tonelab.beats import estimate_tempo, infer_meter


def test_estimate_tempo_for_synthetic_120_bpm_envelope() -> None:
    frame_rate = 100.0
    onset = np.zeros(2_000)
    onset[::50] = 1.0
    bpm, confidence = estimate_tempo(onset, frame_rate)
    assert abs(bpm - 120.0) < 1.0
    assert confidence > 0.2


def test_meter_prefers_repeating_four_beat_accent() -> None:
    onset = np.tile([1.0, 0.2, 0.3, 0.2], 12)
    meter, phase, confidence = infer_meter(onset)
    assert (meter, phase) == (4, 0)
    assert confidence > 0.1

