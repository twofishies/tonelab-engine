from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def beat_analysis() -> dict[str, object]:
    beats = []
    for index in range(32):
        pitch = np.zeros(12)
        pitch[index % 4] = 1.0
        timbre = (np.arange(13) * 0.05 + (index % 8) * 0.01).tolist()
        beats.append(
            {
                "index": index,
                "start": index * 0.5,
                "duration": 0.5,
                "confidence": 0.9,
                "bar_index": index // 4,
                "beat_in_bar": index % 4,
                "segment_indices": [],
                "descriptor": {
                    "pitches": pitch.tolist(),
                    "timbre": timbre,
                    "spectral": [0.1, 0.2, 0.3, 0.01],
                    "loudness_db": -12.0 + (index % 8) * 0.05,
                    "duration": 0.5,
                    "context_chroma": pitch.tolist(),
                    "context_timbre": timbre,
                },
            }
        )
    return {
        "schema_version": "1.0.0",
        "track": {
            "filename": "synthetic.wav",
            "duration": 16.0,
            "sample_rate": 22_050,
            "channels": 1,
            "tempo": 120.0,
            "meter": 4,
        },
        "bars": [],
        "beats": beats,
        "tatums": [],
        "sections": [],
        "segments": [],
        "warnings": [],
    }
