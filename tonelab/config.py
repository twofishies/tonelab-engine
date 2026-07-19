"""Strict, versioned TOML configuration profiles for public engine policies."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
import tomllib


PROFILE_SCHEMA_VERSION = 1
BUILTIN_PROFILES = ("balanced", "conservative", "exploratory", "reverse")

_SCHEMA: dict[str, Any] = {
    "schema_version": int,
    "name": str,
    "analysis": {
        "sample_rate": int,
        "rhythm_backend": str,
        "local_meter": {
            "enabled": bool,
            "band_edges_hz": list,
            "short_window_pulses": int,
            "long_window_pulses": int,
            "window_hop_pulses": int,
            "top_k": int,
            "simple_cycles": list,
            "additive_templates": list,
            "complexity_penalty": (int, float),
            "cycle_length_penalty": (int, float),
            "transition_penalty": (int, float),
            "min_region_pulses": int,
            "crossover_margin": (int, float),
            "ambiguity_threshold": (int, float),
            "polymetric_support_threshold": (int, float),
            "rhythm_novelty_weight": (int, float),
        },
    },
    "similarity": {
        "whole_mix": (int, float),
        "boundary_mix": (int, float),
        "meter_penalty": (int, float),
        "whole_weights": {
            "chroma": (int, float),
            "timbre": (int, float),
            "loudness": (int, float),
            "duration": (int, float),
            "context": (int, float),
            "spectral": (int, float),
        },
        "boundary_weights": {
            "loudness": (int, float),
            "spectral": (int, float),
            "transient": (int, float),
            "waveform": (int, float),
        },
    },
    "graph": {
        "threshold": (int, float),
        "target_branches": (int, float),
        "min_separation": int,
        "max_branches_per_beat": int,
        "target_suppression_radius": int,
        "reverse_only": bool,
        "allow_meter_mismatch": bool,
        "meter_alignment_strength": (int, float),
        "cross_region_penalty": (int, float),
    },
    "traversal": {
        "base_probability": (int, float),
        "probability_ramp": (int, float),
        "maximum_probability": (int, float),
        "recent_target_window": int,
        "long_branch_preference": (int, float),
        "endless": bool,
        "endless_long_branch_preference": (int, float),
        "endless_lookback_beats": int,
    },
    "render": {
        "boundary_mode": str,
        "crossfade_ms": (int, float),
        "minimum_crossfade_ms": (int, float),
        "maximum_crossfade_ms": (int, float),
        "cut_search_ms": (int, float),
        "maximum_entry_gain_db": (int, float),
    },
    "diagnostics": {"enabled": bool},
}


def _profile_path(name: str) -> Path:
    return Path(__file__).with_name("profiles") / f"{name}.toml"


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Invalid TOML configuration {path}: {exc}") from exc


def _validate_shape(value: Mapping[str, Any], schema: Mapping[str, Any], prefix: str = "") -> None:
    for key in value:
        if key not in schema:
            raise ValueError(f"Unknown configuration key: {prefix}{key}")
    for key, item in value.items():
        expected = schema[key]
        location = f"{prefix}{key}"
        if isinstance(expected, dict):
            if not isinstance(item, dict):
                raise ValueError(f"Configuration key {location} must be a table")
            _validate_shape(item, expected, f"{location}.")
        elif not isinstance(item, expected) or isinstance(item, bool) and bool not in (expected if isinstance(expected, tuple) else (expected,)):
            raise ValueError(f"Configuration key {location} has the wrong type")


def _merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _validate_local_meter(values: Mapping[str, Any]) -> None:
    edges = values.get("band_edges_hz", [])
    if not all(isinstance(edge, (int, float)) and edge > 0 for edge in edges):
        raise ValueError("analysis.local_meter.band_edges_hz must contain positive numbers")
    if list(edges) != sorted(float(edge) for edge in edges):
        raise ValueError("analysis.local_meter.band_edges_hz must be strictly increasing")
    if values.get("short_window_pulses", 1) < 4 or values.get("long_window_pulses", 4) < values.get("short_window_pulses", 4):
        raise ValueError("analysis.local_meter windows must satisfy 4 <= short <= long")
    if values.get("window_hop_pulses", 1) < 1 or values.get("top_k", 1) < 1 or values.get("min_region_pulses", 1) < 1:
        raise ValueError("analysis.local_meter hop, top_k, and min_region_pulses must be positive")
    if not all(isinstance(cycle, int) and cycle >= 2 for cycle in values.get("simple_cycles", [])):
        raise ValueError("analysis.local_meter.simple_cycles must contain integers >= 2")
    for template in values.get("additive_templates", []):
        if not isinstance(template, str) or not all(part.isdigit() and int(part) >= 1 for part in template.split("+")):
            raise ValueError(f"analysis.local_meter.additive_templates entry {template!r} is invalid")
    for key in ("complexity_penalty", "cycle_length_penalty", "transition_penalty"):
        if values.get(key, 0) < 0:
            raise ValueError(f"analysis.local_meter.{key} cannot be negative")
    for key in ("crossover_margin", "ambiguity_threshold", "polymetric_support_threshold", "rhythm_novelty_weight"):
        if not 0 <= values.get(key, 0) <= 1:
            raise ValueError(f"analysis.local_meter.{key} must be between 0 and 1")


def _validate_values(data: Mapping[str, Any]) -> None:
    if data.get("schema_version") != PROFILE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported profile schema_version: {data.get('schema_version')!r}")
    required_sections = {"analysis", "similarity", "graph", "traversal", "render", "diagnostics"}
    missing = sorted(required_sections - data.keys())
    if missing:
        raise ValueError("Profile is missing required sections: " + ", ".join(missing))
    analysis = data["analysis"]
    if analysis["sample_rate"] < 8_000:
        raise ValueError("analysis.sample_rate must be at least 8000")
    if analysis["rhythm_backend"] not in {"builtin", "madmom", "essentia"}:
        raise ValueError("analysis.rhythm_backend must be builtin, madmom, or essentia")
    local_meter = analysis.get("local_meter")
    if local_meter is not None:
        _validate_local_meter(local_meter)
    similarity = data["similarity"]
    for group in ("whole_weights", "boundary_weights"):
        values = [float(value) for value in similarity[group].values()]
        if any(value < 0 for value in values) or abs(sum(values) - 1.0) > 1e-6:
            raise ValueError(f"similarity.{group} values must be non-negative and sum to 1")
    mix = float(similarity["whole_mix"]) + float(similarity["boundary_mix"])
    if similarity["whole_mix"] < 0 or similarity["boundary_mix"] < 0 or abs(mix - 1.0) > 1e-6:
        raise ValueError("similarity whole_mix and boundary_mix must be non-negative and sum to 1")
    graph = data["graph"]
    if graph["target_branches"] <= 0 or graph["min_separation"] < 1 or graph["max_branches_per_beat"] < 1:
        raise ValueError("graph density, separation, and branch cap must be positive")
    if graph["target_suppression_radius"] < 0:
        raise ValueError("graph.target_suppression_radius cannot be negative")
    if not 0 <= graph["meter_alignment_strength"] <= 1:
        raise ValueError("graph.meter_alignment_strength must be between 0 and 1")
    if graph.get("cross_region_penalty", 0) < 0:
        raise ValueError("graph.cross_region_penalty cannot be negative")
    traversal = data["traversal"]
    if not 0 <= traversal["base_probability"] <= traversal["maximum_probability"] <= 1:
        raise ValueError("traversal probabilities must satisfy 0 <= base <= maximum <= 1")
    if traversal["probability_ramp"] < 0 or traversal["recent_target_window"] < 0:
        raise ValueError("traversal ramp/window cannot be negative")
    render = data["render"]
    if render["boundary_mode"] not in {"adaptive", "fixed", "hard"}:
        raise ValueError("render.boundary_mode must be adaptive, fixed, or hard")
    if not 0 <= render["minimum_crossfade_ms"] <= render["maximum_crossfade_ms"]:
        raise ValueError("render crossfade bounds are invalid")
    if render["crossfade_ms"] < 0 or render["cut_search_ms"] < 0 or render["maximum_entry_gain_db"] < 0:
        raise ValueError("render durations and gain limit cannot be negative")


@dataclass(frozen=True, slots=True)
class ResolvedProfile:
    """A fully merged profile safe to embed in deterministic artifacts."""

    name: str
    values: dict[str, Any]
    custom_config: str | None = None

    def section(self, name: str) -> dict[str, Any]:
        return deepcopy(self.values[name])

    def artifact_metadata(self, sections: tuple[str, ...] | None = None) -> dict[str, Any]:
        resolved = self.values if sections is None else {section: self.values[section] for section in sections}
        return {
            "name": self.name,
            "schema_version": PROFILE_SCHEMA_VERSION,
            "resolved": deepcopy(resolved),
        }

    def similarity_config(self):
        from .similarity import BoundaryWeights, SimilarityConfig, SimilarityWeights

        similarity = self.values["similarity"]
        return SimilarityConfig(
            whole_weights=SimilarityWeights(**similarity["whole_weights"]),
            boundary_weights=BoundaryWeights(**similarity["boundary_weights"]),
            whole_mix=float(similarity["whole_mix"]),
            boundary_mix=float(similarity["boundary_mix"]),
            meter_penalty=float(similarity["meter_penalty"]),
        )

    def graph_config(self, **overrides: Any):
        from .graph_builder import GraphConfig

        values = self.section("graph")
        values.update({key: value for key, value in overrides.items() if value is not None})
        return GraphConfig(**values, similarity=self.similarity_config(), profile=self.artifact_metadata())

    def traversal_config(self, **overrides: Any):
        from .traversal import TraversalConfig

        values = self.section("traversal")
        values.update({key: value for key, value in overrides.items() if value is not None})
        return TraversalConfig(**values)

    def analysis_kwargs(self, **overrides: Any) -> dict[str, Any]:
        values = self.section("analysis")
        result = {
            "analysis_sample_rate": values["sample_rate"],
            "rhythm_backend": values["rhythm_backend"],
            "local_meter": values.get("local_meter"),
        }
        result.update({key: value for key, value in overrides.items() if value is not None})
        result["profile"] = self.artifact_metadata(("analysis",))
        return result

    def render_kwargs(self, **overrides: Any) -> dict[str, Any]:
        values = self.section("render")
        traversal_overrides: dict[str, Any] = {}
        if "endless" in overrides and overrides["endless"] is not None:
            traversal_overrides["endless"] = overrides.pop("endless")
        values.update({key: value for key, value in overrides.items() if value is not None})
        values["traversal_config"] = self.traversal_config(**traversal_overrides)
        return values


def load_profile(name: str | None = None, config_path: str | Path | None = None) -> ResolvedProfile:
    """Resolve CLI profile + optional partial TOML, rejecting every unknown key."""
    custom: dict[str, Any] = {}
    custom_path: Path | None = None
    if config_path is not None:
        custom_path = Path(config_path).resolve()
        custom = _read_toml(custom_path)
        selector = custom.pop("profile", None)
        if selector is not None and not isinstance(selector, str):
            raise ValueError("Configuration key profile must be a string")
        if name is not None and selector is not None and name != selector:
            raise ValueError("CLI --profile conflicts with the profile selected by the TOML file")
        name = name or selector
    selected = name or "balanced"
    if selected not in BUILTIN_PROFILES:
        raise ValueError(f"Unknown profile {selected!r}; choose one of: {', '.join(BUILTIN_PROFILES)}")
    base = _read_toml(_profile_path(selected))
    _validate_shape(base, _SCHEMA)
    _validate_shape(custom, _SCHEMA)
    resolved = _merge(base, custom)
    resolved["name"] = selected
    _validate_shape(resolved, _SCHEMA)
    _validate_values(resolved)
    return ResolvedProfile(selected, resolved, str(custom_path) if custom_path else None)
