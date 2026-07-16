from __future__ import annotations

from copy import deepcopy
import numpy as np

from tonelab.render_remix import RenderConfig, _render_plan


def _region(loudness: float, transient: float = 0.0) -> dict[str, object]:
    return {
        "loudness_db": loudness,
        "spectral": [0.1, 0.2, 0.3, 0.01],
        "transient_strength": transient,
        "dc_offset": 0.0,
        "zero_crossing_rate": 0.1,
        "edge_value": 0.0,
        "edge_slope": 0.0,
    }


def _analysis() -> dict[str, object]:
    beats = []
    for index in range(4):
        beats.append(
            {
                "index": index,
                "descriptor": {
                    "boundary": {
                        "entry": _region(-10.0 if index == 2 else -20.0),
                        "exit": _region(-20.0),
                    }
                },
            }
        )
    return {"beats": beats}


def _plan() -> dict[str, object]:
    jump_components = {
        "boundary_fallback": 0.0,
        "boundary_loudness": 0.8,
        "boundary_spectral": 0.2,
        "boundary_waveform_risk": 0.1,
    }
    return {
        "decisions": [
            {
                "beat_index": 0,
                "source_start": 0.0,
                "source_duration": 0.5,
                "decision_after": "jump",
                "next_beat": 2,
                "edge": {"type": "jump", "source": 0, "target": 2, "score": 0.9, "components": jump_components},
            },
            {
                "beat_index": 2,
                "source_start": 1.0,
                "source_duration": 0.5,
                "decision_after": "sequential",
                "next_beat": 3,
                "edge": {"type": "sequential", "source": 2, "target": 3, "score": 1.0},
            },
            {
                "beat_index": 3,
                "source_start": 1.5,
                "source_duration": 0.5,
                "decision_after": "restart_fallback",
                "next_beat": 0,
                "edge": {"type": "restart_fallback", "source": 3, "target": 0, "score": 0.0},
            },
        ]
    }


def test_adaptive_treatment_only_modifies_discontinuous_edges() -> None:
    sample_rate = 1_000
    time = np.arange(2_000) / sample_rate
    mono = 0.4 * np.sin(2.0 * np.pi * 37.0 * time)
    audio = np.column_stack((mono, mono * 0.8)).astype(np.float32)
    plan = _plan()
    rendered = _render_plan(
        audio,
        sample_rate,
        plan,
        analysis=_analysis(),
        config=RenderConfig(boundary_mode="adaptive", cut_search_ms=3.0),
        target_samples=None,
    )
    jump = plan["decisions"][0]["transition_render"]
    sequential = plan["decisions"][1]["transition_render"]
    assert jump["mode"] == "adaptive"
    assert 4 <= jump["crossfade_samples"] <= 30
    assert abs(jump["source_adjustment_samples"]) <= 3
    assert abs(jump["target_adjustment_samples"]) <= 3
    assert jump["target_entry_gain_db"] == -3.0
    assert sequential["mode"] == "sample_contiguous"
    assert sequential["crossfade_samples"] == 0
    assert rendered.shape[1] == 2


def test_hard_mode_records_no_treatment() -> None:
    sample_rate = 1_000
    audio = np.zeros((2_000, 2), dtype=np.float32)
    plan = deepcopy(_plan())
    _render_plan(
        audio,
        sample_rate,
        plan,
        analysis=_analysis(),
        config=RenderConfig(boundary_mode="hard"),
        target_samples=None,
    )
    transition = plan["decisions"][0]["transition_render"]
    assert transition["mode"] == "hard"
    assert transition["crossfade_samples"] == 0
    assert transition["source_adjustment_samples"] == 0
    assert transition["target_adjustment_samples"] == 0
    assert transition["target_entry_gain_db"] == 0.0

