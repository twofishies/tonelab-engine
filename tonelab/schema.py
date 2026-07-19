"""Canonical artifacts, atomic JSON I/O, and semantic validation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterable
import json
import math
import os

from jsonschema import Draft202012Validator


ANALYSIS_SCHEMA_VERSION = "1.2.0"
ANALYSIS_SUPPORTED_VERSIONS = ("1.0.0", "1.1.0", "1.2.0")
GRAPH_SCHEMA_VERSION = "1.2.0"
PLAN_SCHEMA_VERSION = "1.1.0"
# Kept as an import-compatible alias for the analysis modules.
SCHEMA_VERSION = ANALYSIS_SCHEMA_VERSION


@dataclass(slots=True)
class Timing:
    start: float
    duration: float
    confidence: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _canonical_payload(value: dict[str, Any]) -> dict[str, Any]:
    """Return semantic content used for a stable artifact identifier.

    Creation time, the identifier itself, and local display paths/names are
    provenance rather than analysis semantics. Generator/configuration versions
    and source fingerprints remain in the hash.
    """
    payload = deepcopy(value)
    payload.pop("artifact_id", None)
    payload.pop("created_utc", None)
    payload.pop("input_audio", None)
    track = payload.get("track")
    if isinstance(track, dict):
        track.pop("path", None)
        track.pop("filename", None)
    payload.pop("source_track", None)
    return payload


def canonical_json_bytes(value: dict[str, Any]) -> bytes:
    return json.dumps(
        _canonical_payload(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def compute_artifact_id(value: dict[str, Any]) -> str:
    return f"sha256:{sha256(canonical_json_bytes(value)).hexdigest()}"


def finalize_artifact(value: dict[str, Any], artifact_type: str, schema_version: str) -> dict[str, Any]:
    value["schema_version"] = schema_version
    value["artifact_type"] = artifact_type
    value["artifact_id"] = compute_artifact_id(value)
    return value


def artifact_id_error(value: dict[str, Any]) -> str | None:
    actual = value.get("artifact_id")
    if actual is None:
        return "missing artifact_id"
    expected = compute_artifact_id(value)
    if actual != expected:
        return f"artifact_id mismatch: stored {actual}, computed {expected}"
    return None


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def write_json(path: str | Path, value: dict[str, Any]) -> None:
    """Atomically replace a JSON artifact after serialisation succeeds."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def ensure_output_available(path: str | Path, *, force: bool) -> None:
    if Path(path).exists() and not force:
        raise FileExistsError(f"Output already exists: {path}. Pass --force to replace it.")


def _schema_errors(value: dict[str, Any], filename: str) -> list[str]:
    schema_path = Path(__file__).parents[1] / "schema" / filename
    with schema_path.open("r", encoding="utf-8") as handle:
        validator = Draft202012Validator(json.load(handle))
    errors: list[str] = []
    for error in sorted(validator.iter_errors(value), key=lambda item: list(item.absolute_path)):
        location = ".".join(str(item) for item in error.absolute_path) or "$"
        errors.append(f"schema {location}: {error.message}")
    return errors


def _is_finite_vector(value: Any, length: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) == length
        and all(isinstance(item, (int, float)) and math.isfinite(float(item)) for item in value)
    )


def _timing_errors(items: Iterable[dict[str, Any]], label: str, track_duration: float) -> list[str]:
    errors: list[str] = []
    previous = -math.inf
    for index, item in enumerate(items):
        try:
            start = float(item["start"])
            duration = float(item["duration"])
            confidence = float(item["confidence"])
        except (KeyError, TypeError, ValueError):
            errors.append(f"{label} {index} has invalid timing fields")
            continue
        if not all(math.isfinite(value) for value in (start, duration, confidence)):
            errors.append(f"{label} {index} timing is not finite")
        if start < 0 or start <= previous:
            errors.append(f"{label} {index} start is negative or not strictly increasing")
        if duration <= 0:
            errors.append(f"{label} {index} has non-positive duration")
        if not 0 <= confidence <= 1:
            errors.append(f"{label} {index} confidence is outside [0,1]")
        if start + duration > track_duration + 1e-3:
            errors.append(f"{label} {index} extends beyond the track")
        previous = start
    return errors


def _hypothesis_errors(hypothesis: Any, label: str) -> list[str]:
    if hypothesis is None:
        return []
    if not isinstance(hypothesis, dict):
        return [f"{label} is not an object"]
    errors: list[str] = []
    cycle = hypothesis.get("cycle_pulses")
    groups = hypothesis.get("groups")
    if not isinstance(cycle, int) or cycle < 2:
        errors.append(f"{label} cycle_pulses must be an integer >= 2")
    if not isinstance(groups, list) or not groups or any(not isinstance(g, int) or g < 1 for g in groups):
        errors.append(f"{label} groups must be positive integers")
    elif isinstance(cycle, int) and sum(groups) != cycle:
        errors.append(f"{label} groups must sum to cycle_pulses")
    phase = hypothesis.get("phase")
    if not isinstance(phase, int) or phase < 0 or (isinstance(cycle, int) and cycle >= 2 and phase >= cycle):
        errors.append(f"{label} phase must be an integer in [0, cycle_pulses)")
    confidence = hypothesis.get("confidence")
    if not isinstance(confidence, (int, float)) or not 0 <= float(confidence) <= 1:
        errors.append(f"{label} confidence is outside [0,1]")
    return errors


def _rhythm_errors(value: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    regions = value.get("rhythm_regions")
    rhythm = value.get("rhythm")
    beats = value.get("beats", [])
    if rhythm is not None:
        if not isinstance(rhythm.get("pulse_bpm"), (int, float)) or not math.isfinite(float(rhythm.get("pulse_bpm", math.nan))):
            errors.append("rhythm pulse_bpm is not finite")
        for index, tactus in enumerate(rhythm.get("tactus_hypotheses", [])):
            if not isinstance(tactus.get("confidence"), (int, float)) or not 0 <= float(tactus["confidence"]) <= 1:
                errors.append(f"rhythm tactus hypothesis {index} confidence is outside [0,1]")
    if regions is None:
        return errors
    if rhythm is None:
        errors.append("rhythm_regions requires the rhythm block")
    for index, region in enumerate(regions):
        if region.get("index") != index:
            errors.append(f"rhythm region {index} index field is inconsistent")
        classification = region.get("classification")
        if classification == "metered" and region.get("dominant_hypothesis") is None:
            errors.append(f"rhythm region {index} is metered but has no dominant hypothesis")
        if classification == "metric_crossover":
            if not isinstance(region.get("boundary_uncertainty_seconds"), (int, float)):
                errors.append(f"rhythm region {index} crossover is missing boundary_uncertainty_seconds")
            for key in ("from_hypothesis", "to_hypothesis"):
                errors.extend(_hypothesis_errors(region.get(key), f"rhythm region {index} {key}"))
        errors.extend(_hypothesis_errors(region.get("dominant_hypothesis"), f"rhythm region {index} dominant hypothesis"))
        for h_index, hypothesis in enumerate(region.get("hypotheses", [])):
            errors.extend(_hypothesis_errors(hypothesis, f"rhythm region {index} hypothesis {h_index}"))
    non_crossover = [region for region in regions if region.get("classification") != "metric_crossover"]
    for left, right in zip(non_crossover[:-1], non_crossover[1:]):
        if float(right.get("start", 0.0)) < float(left.get("start", 0.0)):
            errors.append("rhythm regions are not ordered by start time")
            break
    region_count = len(regions)
    for index, beat in enumerate(beats):
        region_index = beat.get("rhythm_region")
        if region_index is not None and (not isinstance(region_index, int) or region_index not in range(region_count)):
            errors.append(f"beat {index} references invalid rhythm region {region_index}")
        local = beat.get("local_meter")
        if local is not None:
            errors.extend(_hypothesis_errors({**local, "phase": local.get("phase", 0)}, f"beat {index} local_meter"))
            position = local.get("position_in_cycle")
            cycle = local.get("cycle_pulses")
            if not isinstance(position, int) or (isinstance(cycle, int) and not 0 <= position < cycle):
                errors.append(f"beat {index} local_meter position_in_cycle is out of range")
            beat_in_bar = beat.get("beat_in_bar")
            if beat_in_bar is not None and beat_in_bar != position:
                errors.append(f"beat {index} beat_in_bar contradicts local_meter position_in_cycle")
        elif beat.get("beat_in_bar") is None and beat.get("bar_index") is not None:
            errors.append(f"beat {index} has a bar_index without a defensible beat_in_bar projection")
    return errors


def check_analysis(value: dict[str, Any]) -> list[str]:
    errors = _schema_errors(value, "analysis.schema.json")
    for key in ("schema_version", "track", "bars", "beats", "segments"):
        if key not in value:
            errors.append(f"missing analysis key: {key}")
    if errors and not isinstance(value.get("track"), dict):
        return list(dict.fromkeys(errors))
    track = value.get("track", {})
    track_duration = float(track.get("duration", 0.0))
    beats = value.get("beats", [])
    segments = value.get("segments", [])
    for label in ("bars", "beats", "tatums", "sections", "segments"):
        errors.extend(_timing_errors(value.get(label, []), label[:-1], track_duration))
    for index, beat in enumerate(beats):
        descriptor = beat.get("descriptor", {})
        if int(beat.get("index", -1)) != index:
            errors.append(f"beat {index} index field is inconsistent")
        for key, length in (
            ("pitches", 12),
            ("timbre", 13),
            ("spectral", 4),
            ("context_chroma", 12),
            ("context_timbre", 13),
        ):
            if not _is_finite_vector(descriptor.get(key), length):
                errors.append(f"beat {index} descriptor {key} must contain {length} finite numbers")
        if not math.isfinite(float(descriptor.get("loudness_db", math.nan))):
            errors.append(f"beat {index} loudness_db is not finite")
        boundary_required = value.get("analysis_config", {}).get("feature_backend") == "builtin-stft-boundary-v2"
        boundary = descriptor.get("boundary")
        if boundary_required and not isinstance(boundary, dict):
            errors.append(f"beat {index} is missing boundary-v1 descriptors")
        if isinstance(boundary, dict):
            if boundary.get("version") != "boundary-v1":
                errors.append(f"beat {index} boundary descriptor version is unsupported")
            for side in ("entry", "exit"):
                region = boundary.get(side, {})
                if not _is_finite_vector(region.get("spectral"), 4):
                    errors.append(f"beat {index} boundary {side} spectral must contain 4 finite numbers")
                for key in (
                    "window_start",
                    "window_duration",
                    "loudness_db",
                    "transient_strength",
                    "dc_offset",
                    "zero_crossing_rate",
                    "edge_value",
                    "edge_slope",
                ):
                    if not isinstance(region.get(key), (int, float)) or not math.isfinite(float(region[key])):
                        errors.append(f"beat {index} boundary {side} {key} is not finite")
        for segment_index in beat.get("segment_indices", []):
            if not isinstance(segment_index, int) or segment_index not in range(len(segments)):
                errors.append(f"beat {index} references invalid segment {segment_index}")
    for index, segment in enumerate(segments):
        if int(segment.get("index", -1)) != index:
            errors.append(f"segment {index} index field is inconsistent")
        if not _is_finite_vector(segment.get("pitches"), 12):
            errors.append(f"segment {index} pitches must contain 12 finite numbers")
        if not _is_finite_vector(segment.get("timbre"), 13):
            errors.append(f"segment {index} timbre must contain 13 finite numbers")
        beat_index = segment.get("beat_index")
        if beat_index is not None and (not isinstance(beat_index, int) or beat_index not in range(len(beats))):
            errors.append(f"segment {index} references invalid beat {beat_index}")
    if segments:
        gap_tolerance = 512 / max(float(track.get("analysis_sample_rate", 22_050)), 1.0) + 1e-6
        if abs(float(segments[0]["start"])) > gap_tolerance:
            errors.append("segments do not start near track time zero")
        for left, right in zip(segments[:-1], segments[1:]):
            gap = float(right["start"]) - (float(left["start"]) + float(left["duration"]))
            if abs(gap) > gap_tolerance:
                errors.append(f"segment coverage gap/overlap {gap:.6f}s exceeds one analysis hop")
                break
        final_end = float(segments[-1]["start"]) + float(segments[-1]["duration"])
        if abs(final_end - track_duration) > gap_tolerance:
            errors.append("segments do not cover the track end")
    errors.extend(_rhythm_errors(value))
    if value.get("schema_version") in ("1.1.0", ANALYSIS_SCHEMA_VERSION):
        if value.get("artifact_type") != "analysis":
            errors.append("artifact_type must be analysis")
        identifier_error = artifact_id_error(value)
        if identifier_error:
            errors.append(identifier_error)
        fingerprint = value.get("source_fingerprint", {})
        if fingerprint.get("algorithm") != "sha256-decoded-pcm-f32le-v1" or not isinstance(fingerprint.get("value"), str):
            errors.append("source_fingerprint is missing or unsupported")
    return list(dict.fromkeys(errors))


def check_graph(value: dict[str, Any], analysis: dict[str, Any] | int | None = None) -> list[str]:
    errors = _schema_errors(value, "graph.schema.json")
    for key in ("schema_version", "beat_count", "parameters", "edges", "statistics"):
        if key not in value:
            errors.append(f"missing graph key: {key}")
    beat_count = len(analysis.get("beats", [])) if isinstance(analysis, dict) else analysis
    if beat_count is not None and value.get("beat_count") != beat_count:
        errors.append("graph beat_count does not match analysis")
    count = int(value.get("beat_count", 0))
    sequential_pairs: set[tuple[int, int]] = set()
    for index, edge in enumerate(value.get("edges", [])):
        source, target = edge.get("source", -1), edge.get("target", -1)
        if source not in range(count):
            errors.append(f"edge {index} source is out of range")
        if target not in range(count):
            errors.append(f"edge {index} target is out of range")
        if edge.get("type") == "sequential":
            sequential_pairs.add((source, target))
            if target != source + 1:
                errors.append(f"edge {index} is not a valid sequential edge")
        elif edge.get("type") == "jump":
            matched_source = edge.get("matched_source", source)
            separation_source = matched_source if isinstance(matched_source, int) else source
            if value.get("schema_version") == GRAPH_SCHEMA_VERSION:
                if matched_source not in range(count):
                    errors.append(f"jump edge {index} matched_source is out of range")
                elif not isinstance(source, int) or matched_source != (source + 1) % count:
                    errors.append(f"jump edge {index} must branch immediately before matched_source")
            minimum = int(value.get("parameters", {}).get("min_separation", 0))
            if isinstance(target, int) and isinstance(separation_source, int) and abs(target - separation_source) < minimum:
                errors.append(f"jump edge {index} violates min_separation")
            if value.get("parameters", {}).get("reverse_only") and target >= source:
                errors.append(f"jump edge {index} violates reverse_only")
    expected_sequential = {(index, index + 1) for index in range(max(0, count - 1))}
    if sequential_pairs != expected_sequential:
        errors.append("graph does not contain exactly the required sequential edges")
    if value.get("schema_version") == GRAPH_SCHEMA_VERSION:
        if value.get("artifact_type") != "graph":
            errors.append("artifact_type must be graph")
        identifier_error = artifact_id_error(value)
        if identifier_error:
            errors.append(identifier_error)
        if isinstance(analysis, dict):
            if value.get("analysis_artifact_id") != analysis.get("artifact_id"):
                errors.append("graph analysis_artifact_id does not match analysis")
            if value.get("source_fingerprint") != analysis.get("source_fingerprint"):
                errors.append("graph source_fingerprint does not match analysis")
    return list(dict.fromkeys(errors))


def check_plan(value: dict[str, Any], analysis: dict[str, Any], graph: dict[str, Any]) -> list[str]:
    errors = _schema_errors(value, "plan.schema.json")
    if value.get("artifact_type") != "plan":
        errors.append("artifact_type must be plan")
    identifier_error = artifact_id_error(value)
    if identifier_error:
        errors.append(identifier_error)
    if value.get("analysis_artifact_id") != analysis.get("artifact_id"):
        errors.append("plan analysis_artifact_id does not match analysis")
    if value.get("graph_artifact_id") != graph.get("artifact_id"):
        errors.append("plan graph_artifact_id does not match graph")
    if value.get("source_fingerprint") != analysis.get("source_fingerprint"):
        errors.append("plan source_fingerprint does not match analysis")
    beat_count = len(analysis.get("beats", []))
    stage = value.get("stage", "rendered" if value.get("schema_version") == "1.0.0" else None)
    previous_output = -math.inf
    for index, decision in enumerate(value.get("decisions", [])):
        if decision.get("beat_index", -1) not in range(beat_count):
            errors.append(f"plan decision {index} beat_index is invalid")
        if decision.get("next_beat", -1) not in range(beat_count):
            errors.append(f"plan decision {index} next_beat is invalid")
        output_start = float(decision.get("output_start", math.nan))
        if not math.isfinite(output_start) or output_start < previous_output:
            errors.append(f"plan decision {index} output_start is invalid")
        previous_output = output_start
        if value.get("schema_version") == PLAN_SCHEMA_VERSION:
            edge = decision.get("edge", {})
            if edge.get("source") != decision.get("beat_index") or edge.get("target") != decision.get("next_beat"):
                errors.append(f"plan decision {index} edge does not match beat_index/next_beat")
            if edge.get("type") != decision.get("decision_after"):
                errors.append(f"plan decision {index} edge type does not match decision_after")
            if stage == "rendered" and index < len(value.get("decisions", [])) - 1:
                render = decision.get("render", {})
                transition = decision.get("transition_render", {})
                if transition.get("edge_type") != decision.get("decision_after"):
                    errors.append(f"plan decision {index} transition_render edge type is inconsistent")
                if decision.get("decision_after") == "sequential":
                    if transition.get("mode") != "sample_contiguous" or transition.get("crossfade_samples") != 0:
                        errors.append(f"plan decision {index} sequential transition is not sample-contiguous")
                next_render = value["decisions"][index + 1].get("render", {})
                expected_start = render.get("output_end_sample", 0) - next_render.get("incoming_crossfade_samples", 0)
                if next_render.get("output_start_sample") != expected_start:
                    errors.append(f"plan decision {index + 1} output placement is inconsistent with overlap")
        if stage == "rendered":
            render = decision.get("render", {})
            if render.get("output_start_sample", -1) < 0 or render.get("output_end_sample", 0) <= render.get("output_start_sample", -1):
                errors.append(f"plan decision {index} render sample placement is invalid")
            if index == 0 and render.get("incoming_crossfade_samples") != 0:
                errors.append("first plan decision must not have an incoming crossfade")
    if stage == "rendered" and abs(float(value.get("requested_duration", 0.0)) - float(value.get("rendered_duration", -1.0))) > 1e-9:
        errors.append("plan rendered_duration does not match requested_duration")
    decisions = value.get("decisions", [])
    if stage == "rendered" and decisions and decisions[-1].get("render", {}).get("output_end_sample") != value.get("render", {}).get("sample_count"):
        errors.append("plan decisions do not cover the rendered sample count")
    if value.get("schema_version") == PLAN_SCHEMA_VERSION:
        if value.get("plan_semantics_version") != "beat-then-edge-v1":
            errors.append("unsupported plan_semantics_version")
        if stage not in ("abstract", "rendered"):
            errors.append("plan stage must be abstract or rendered")
        if stage == "rendered" and float(value.get("render", {}).get("output_peak", math.inf)) > 1.0:
            errors.append("rendered output peak exceeds 1.0")
    return list(dict.fromkeys(errors))
