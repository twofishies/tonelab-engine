from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tonelab.analyze import analyze_file
from tonelab.config import load_profile
from tonelab.features import extract_frame_features
from tonelab.meter import LocalMeterConfig, analyze_local_meter, parse_templates
from tonelab.schema import check_analysis
from tonelab.similarity import rhythm_compatibility, distance_components, fit_stats

SAMPLE_RATE = 22_050
PULSE = 0.25


def _accent_audio(sections: list[tuple[list[float], int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Render click audio from (cycle accent weights, cycle count) sections.

    Strong accents (>= 0.9) use a low tone so the low band carries the metre,
    weaker accents a mid tone. Returns (audio, beat_times, beat_durations, duration).
    """
    accents: list[float] = []
    for weights, cycles in sections:
        accents.extend(list(weights) * cycles)
    duration = len(accents) * PULSE + 0.5
    audio = np.zeros(int(duration * SAMPLE_RATE))
    length = int(0.05 * SAMPLE_RATE)
    envelope = np.exp(-np.linspace(0.0, 9.0, length))
    for index, accent in enumerate(accents):
        start = int(index * PULSE * SAMPLE_RATE)
        frequency = 100.0 if accent >= 0.9 else 1200.0
        tone = accent * envelope * np.sin(2.0 * np.pi * frequency * np.arange(length) / SAMPLE_RATE)
        audio[start : start + length] += tone
    times = np.arange(len(accents)) * PULSE
    durations = np.full(len(accents), PULSE)
    return audio, times, durations, duration


def _local_meter(sections: list[tuple[list[float], int]], config: LocalMeterConfig | None = None):
    audio, times, durations, duration = _accent_audio(sections)
    frames = extract_frame_features(audio, SAMPLE_RATE)
    return analyze_local_meter(frames, SAMPLE_RATE, times, durations, 60.0 / PULSE, duration, config)


FOUR_FOUR = [1.0, 0.3, 0.55, 0.3]
SEVEN_223 = [1.0, 0.3, 0.75, 0.3, 0.75, 0.3, 0.3]


def test_steady_duple_meter_is_one_metered_region() -> None:
    result = _local_meter([(FOUR_FOUR, 32)])
    metered = [r for r in result.regions if r["classification"] == "metered"]
    assert metered, "steady duple content must produce a metered region"
    total = sum(float(r["duration"]) for r in result.regions)
    covered = sum(float(r["duration"]) for r in metered)
    assert covered / total >= 0.6
    dominant = max(metered, key=lambda r: float(r["duration"]))["dominant_hypothesis"]
    assert dominant["cycle_pulses"] % 2 == 0 and dominant["cycle_pulses"] % 7 != 0
    assert 0.0 <= dominant["confidence"] <= 1.0
    assert result.summary
    # Beat assignments in a metered region carry a full local metre projection.
    projected = [a["local_meter"] for a in result.beat_assignments if a["local_meter"] is not None]
    assert projected
    for local in projected:
        assert 0 <= local["position_in_cycle"] < local["cycle_pulses"]
        assert sum(local["groups"]) == local["cycle_pulses"]


def test_meter_change_produces_distinct_regions() -> None:
    result = _local_meter([(FOUR_FOUR, 16), (SEVEN_223, 10)])
    non_crossover = [r for r in result.regions if r["classification"] != "metric_crossover"]
    assert len(non_crossover) >= 2, "a metre change must split the track into regions"
    cycles = {
        r["dominant_hypothesis"]["cycle_pulses"]
        for r in non_crossover
        if r.get("dominant_hypothesis")
    }
    assert any(cycle % 7 == 0 for cycle in cycles), f"expected a septuple region, got cycles {cycles}"
    assert any(cycle % 7 != 0 for cycle in cycles), f"expected a duple region, got cycles {cycles}"


def test_unmetered_noise_keeps_invariants() -> None:
    rng = np.random.default_rng(7)
    n_pulses = 96
    duration = n_pulses * PULSE + 0.5
    audio = 0.2 * rng.standard_normal(int(duration * SAMPLE_RATE))
    frames = extract_frame_features(audio, SAMPLE_RATE)
    times = np.arange(n_pulses) * PULSE
    result = analyze_local_meter(
        frames, SAMPLE_RATE, times, np.full(n_pulses, PULSE), 60.0 / PULSE, duration, None
    )
    assert result.regions, "even unmetered audio must be covered by regions"
    for region in result.regions:
        assert 0.0 <= float(region["confidence"]) <= 1.0
    for assignment in result.beat_assignments:
        local = assignment["local_meter"]
        if local is not None:
            assert 0 <= local["position_in_cycle"] < local["cycle_pulses"]
    assert len(result.beat_novelty) == n_pulses


def test_templates_parse_and_deduplicate() -> None:
    config = LocalMeterConfig(simple_cycles=(4, 7), additive_templates=("2+2+3", "3+4", "2+2+3"))
    templates = parse_templates(config)
    labels = [template.label for template in templates]
    assert labels == ["4", "7", "2+2+3", "3+4"]
    weights = dict(zip(labels, (template.weights() for template in templates)))
    assert weights["2+2+3"][0] == 1.0
    assert weights["2+2+3"][2] == weights["2+2+3"][4] == 0.6


def _beat(cycle: int, groups: list[int], position: int, confidence: float, region: int = 0) -> dict:
    return {
        "rhythm_region": region,
        "local_meter": {
            "cycle_pulses": cycle,
            "groups": groups,
            "position_in_cycle": position,
            "phase": 0,
            "confidence": confidence,
        },
    }


class TestRhythmCompatibility:
    def test_legacy_beats_return_none(self) -> None:
        assert rhythm_compatibility({"beat_in_bar": 0}, {"beat_in_bar": 0}) is None

    def test_same_cycle_same_position_is_fully_compatible(self) -> None:
        result = rhythm_compatibility(_beat(4, [4], 1, 1.0), _beat(4, [4], 1, 1.0))
        assert result["score"] == 1.0
        assert result["cycle_relation"] == "same"
        assert result["phase_match"] == 1.0
        assert not result["hard_mismatch"]

    def test_confident_off_position_is_hard_mismatch(self) -> None:
        result = rhythm_compatibility(_beat(4, [4], 1, 1.0), _beat(4, [4], 3, 1.0))
        assert result["hard_mismatch"]
        assert result["score"] < 0.5

    def test_low_confidence_never_hard_rejects(self) -> None:
        result = rhythm_compatibility(_beat(4, [4], 1, 0.2), _beat(4, [4], 3, 0.2))
        assert not result["hard_mismatch"]
        assert abs(result["score"] - 0.5) < 0.15, "uncertain beats stay near neutral"

    def test_ambiguous_beats_are_neutral(self) -> None:
        both = rhythm_compatibility({"local_meter": None}, {"local_meter": None})
        assert both["score"] == 0.5 and both["ambiguous"] == 1.0 and not both["hard_mismatch"]
        one = rhythm_compatibility(_beat(4, [4], 0, 1.0), {"local_meter": None})
        assert one["ambiguous"] == 1.0 and not one["hard_mismatch"]

    def test_related_cycles_align_mod_smaller(self) -> None:
        result = rhythm_compatibility(_beat(4, [4], 1, 1.0), _beat(8, [8], 5, 1.0))
        assert result["cycle_relation"] == "related"
        assert result["phase_match"] == 1.0
        assert result["score"] > 0.5

    def test_unrelated_cycles_prefer_shared_downbeat(self) -> None:
        downbeats = rhythm_compatibility(_beat(4, [4], 0, 1.0), _beat(7, [2, 2, 3], 0, 1.0))
        offbeats = rhythm_compatibility(_beat(4, [4], 1, 1.0), _beat(7, [2, 2, 3], 3, 1.0))
        assert downbeats["cycle_relation"] == "unrelated"
        assert downbeats["score"] > offbeats["score"]
        assert offbeats["hard_mismatch"]

    def test_cross_region_is_flagged(self) -> None:
        result = rhythm_compatibility(_beat(4, [4], 0, 1.0, region=0), _beat(4, [4], 0, 1.0, region=2))
        assert result["cross_region"]


def _full_beat(index: int, rng: np.random.Generator, **rhythm) -> dict:
    return {
        "index": index,
        "start": index * 0.5,
        "duration": 0.5,
        "confidence": 0.8,
        "bar_index": index // 4,
        "beat_in_bar": rhythm.get("local_meter", {}).get("position_in_cycle") if rhythm.get("local_meter") else None,
        "descriptor": {
            "pitches": list(rng.random(12)),
            "timbre": list(rng.random(13)),
            "spectral": list(rng.random(4)),
            "loudness_db": -20.0 + float(rng.random()),
            "duration": 0.5,
            "context_chroma": list(rng.random(12)),
            "context_timbre": list(rng.random(13)),
        },
        **rhythm,
    }


def test_distance_components_uses_rhythm_compatibility() -> None:
    rng = np.random.default_rng(11)
    beats = [
        _full_beat(index, rng, **_beat(4, [4], index % 4, 0.9, region=index // 8))
        for index in range(16)
    ]
    stats = fit_stats(beats)
    aligned = distance_components(beats[0], beats[4], stats)
    assert np.isfinite(aligned["total"])
    assert aligned["rhythm_compatibility"] > 0.9
    mismatch = distance_components(beats[0], beats[5], stats)
    assert mismatch["total"] == float("inf")
    assert mismatch["ineligible_reason"] == "rhythm_incompatible"
    soft = distance_components(beats[0], beats[5], stats, meter_alignment_strength=0.5)
    assert np.isfinite(soft["total"]) and soft["meter_penalty"] > 0.0
    same_region = distance_components(beats[0], beats[4], stats, cross_region_penalty=0.2)
    cross_region = distance_components(beats[0], beats[12], stats, cross_region_penalty=0.2)
    assert cross_region["rhythm_cross_region_penalty"] == 0.2
    assert same_region["rhythm_cross_region_penalty"] == 0.0


def test_distance_components_legacy_fallback() -> None:
    rng = np.random.default_rng(13)
    beats = []
    for index in range(8):
        beat = _full_beat(index, rng)
        beat.pop("local_meter", None)
        beat.pop("rhythm_region", None)
        beat["beat_in_bar"] = index % 4
        beats.append(beat)
    stats = fit_stats(beats)
    assert np.isfinite(distance_components(beats[0], beats[4], stats)["total"])
    assert distance_components(beats[0], beats[5], stats)["total"] == float("inf")


def test_profile_local_meter_validation(tmp_path: Path) -> None:
    profile = load_profile("balanced")
    section = profile.section("analysis")["local_meter"]
    assert section["enabled"] is True
    assert profile.section("graph")["cross_region_penalty"] >= 0.0

    bad_window = tmp_path / "bad-window.toml"
    bad_window.write_text("[analysis.local_meter]\nshort_window_pulses = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="short <= long|windows"):
        load_profile("balanced", bad_window)

    bad_template = tmp_path / "bad-template.toml"
    bad_template.write_text('[analysis.local_meter]\nadditive_templates = ["2+x"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="additive_templates"):
        load_profile("balanced", bad_template)

    bad_penalty = tmp_path / "bad-penalty.toml"
    bad_penalty.write_text("[graph]\ncross_region_penalty = -0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cross_region_penalty"):
        load_profile("balanced", bad_penalty)


def _write_wav(path: Path, sections: list[tuple[list[float], int]]) -> None:
    audio, _, _, _ = _accent_audio(sections)
    sf.write(path, audio.astype(np.float32), SAMPLE_RATE)


def test_analyze_file_emits_local_meter(tmp_path: Path) -> None:
    source = tmp_path / "meter.wav"
    _write_wav(source, [(FOUR_FOUR, 24)])
    analysis = analyze_file(source)
    assert not check_analysis(analysis)
    assert analysis["schema_version"] == "1.2.0"
    assert analysis["analysis_config"]["local_meter"]["applied"] is True
    rhythm = analysis["rhythm"]
    assert rhythm["analysis_method"] == "local-multiband-meter-v1"
    assert rhythm["pulse_bpm"] > 0
    assert rhythm["tactus_hypotheses"]
    assert analysis["rhythm_regions"]
    assert analysis["track"]["meter_summary"]
    for beat in analysis["beats"]:
        assert "local_meter" in beat and "rhythm_region" in beat
        if beat["local_meter"] is None:
            assert beat["beat_in_bar"] is None and beat["bar_index"] is None
        else:
            assert beat["beat_in_bar"] == beat["local_meter"]["position_in_cycle"]
    for bar in analysis["bars"]:
        assert bar["cycle_pulses"] >= 2 and "rhythm_region" in bar


def test_analyze_file_local_meter_disabled(tmp_path: Path) -> None:
    source = tmp_path / "legacy.wav"
    _write_wav(source, [(FOUR_FOUR, 24)])
    analysis = analyze_file(source, local_meter={"enabled": False})
    assert not check_analysis(analysis)
    assert "rhythm" not in analysis and "rhythm_regions" not in analysis
    assert analysis["analysis_config"]["local_meter"]["applied"] is False
    for beat in analysis["beats"]:
        assert isinstance(beat["beat_in_bar"], int)


def test_analyze_file_meter_override_disables_local_meter(tmp_path: Path) -> None:
    source = tmp_path / "override.wav"
    _write_wav(source, [(FOUR_FOUR, 24)])
    analysis = analyze_file(source, meter=4)
    assert not check_analysis(analysis)
    assert "rhythm_regions" not in analysis
    assert analysis["analysis_config"]["local_meter"]["applied"] is False
