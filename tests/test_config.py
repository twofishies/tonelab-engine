from __future__ import annotations

from pathlib import Path

import pytest

from tonelab.config import BUILTIN_PROFILES, load_profile
from tonelab.graph_builder import build_graph


def test_all_builtin_profiles_are_complete_and_valid() -> None:
    resolved = [load_profile(name) for name in BUILTIN_PROFILES]
    assert [item.name for item in resolved] == list(BUILTIN_PROFILES)
    assert resolved[0].section("graph")["target_branches"] == 1.2
    assert resolved[-1].section("graph")["reverse_only"] is True
    assert resolved[1].section("similarity")["boundary_mix"] > resolved[0].section("similarity")["boundary_mix"]


def test_partial_toml_overrides_named_profile(tmp_path: Path) -> None:
    path = tmp_path / "custom.toml"
    path.write_text('profile = "conservative"\n[graph]\ntarget_branches = 0.4\n', encoding="utf-8")
    profile = load_profile(config_path=path)
    assert profile.name == "conservative"
    assert profile.section("graph")["target_branches"] == 0.4
    assert profile.section("graph")["max_branches_per_beat"] == 2
    assert profile.custom_config == str(path.resolve())
    assert "custom_config" not in profile.artifact_metadata()


def test_unknown_configuration_keys_are_errors(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text("[graph]\ntarget_branchez = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="graph.target_branchez"):
        load_profile(config_path=path)


def test_invalid_weight_sum_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad-weights.toml"
    path.write_text("[similarity.whole_weights]\nchroma = 0.9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sum to 1"):
        load_profile(config_path=path)


def test_resolved_profile_drives_graph_and_is_embedded(beat_analysis: dict[str, object]) -> None:
    profile = load_profile("reverse")
    graph = build_graph(beat_analysis, profile.graph_config())
    jumps = [edge for edge in graph["edges"] if edge["type"] == "jump"]
    assert all(edge["target"] < edge["source"] for edge in jumps)
    assert graph["profile"]["name"] == "reverse"
    assert graph["similarity"]["mix_weights"] == {"whole": 0.8, "boundary": 0.2}


def test_explicit_values_override_profile_policy() -> None:
    config = load_profile("reverse").graph_config(target_branches=0.3, reverse_only=False)
    assert config.target_branches == 0.3
    assert config.reverse_only is False
