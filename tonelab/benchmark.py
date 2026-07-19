"""Resumable sample-corpus benchmark and listening-acceptance reporting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, Callable
import json
import platform
import subprocess

import numpy as np

from . import __version__
from .analyze import analyze_to_file
from .audition import create_auditions, create_paired_auditions
from .config import BUILTIN_PROFILES, ResolvedProfile, load_profile
from .diagnostics import create_diagnostics
from .graph_builder import GraphConfig, build_graph_file
from .render_remix import render_remix_files
from .schema import check_analysis, check_graph, check_plan, finalize_artifact, read_json, write_json


AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".oga", ".m4a", ".aiff", ".aif"}
BENCHMARK_SCHEMA_VERSION = "1.0.0"


@dataclass(slots=True)
class BenchmarkConfig:
    """Reproducible balanced-profile workload configuration."""

    profile: str = "balanced"
    seeds: tuple[int, ...] = (1, 42, 2026)
    mix_minutes: float = 2.0
    reliability_minutes: float = 10.0
    auditions_per_stratum: int = 5
    target_branches: float = 1.2
    include_diagnostics: bool = True
    include_auditions: bool = True
    include_mixes: bool = True
    include_reliability_render: bool = True
    resolved_profile: dict[str, Any] | None = None

    def validate(self) -> None:
        if self.profile not in BUILTIN_PROFILES:
            raise ValueError(f"unknown benchmark profile: {self.profile}")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("benchmark seeds must be non-empty and unique")
        if self.mix_minutes <= 0 or self.reliability_minutes <= 0:
            raise ValueError("render durations must be positive")
        if self.auditions_per_stratum < 1:
            raise ValueError("auditions_per_stratum must be at least 1")
        if self.target_branches <= 0:
            raise ValueError("target_branches must be positive")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["seeds"] = list(self.seeds)
        return value


def discover_audio_files(source_dir: str | Path) -> list[Path]:
    """Return supported corpus files in deterministic case-insensitive order."""
    root = Path(source_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"Benchmark source directory does not exist: {root}")
    return sorted(
        (path for path in root.iterdir() if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS),
        key=lambda path: (path.name.casefold(), path.name),
    )


def graph_quality_gates(analysis: dict[str, Any], graph: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the balanced-profile real-sample graph recommendations."""
    beats = analysis["beats"]
    jumps = [edge for edge in graph["edges"] if edge.get("type") == "jump"]
    beat_count = len(beats)
    meter = max(1, int(analysis["track"].get("meter", 4)))
    spans = [abs(int(edge["target"]) - int(edge.get("matched_source", edge["source"]))) for edge in jumps]
    sources = {int(edge["source"]) for edge in jumps}
    def _bar_position(beat: dict[str, Any]) -> int | None:
        local = beat.get("local_meter")
        if local is not None:
            return int(local["position_in_cycle"])
        position = beat.get("beat_in_bar")
        return int(position) if position is not None else None

    def _mismatch(edge: dict[str, Any]) -> bool:
        left = _bar_position(beats[int(edge.get("matched_source", edge["source"]))])
        right = _bar_position(beats[int(edge["target"])])
        # Ambiguous beats cannot be counted as metric violations.
        if left is None or right is None:
            return False
        return left != right

    invalid_meter = sum(_mismatch(edge) for edge in jumps)
    radius = int(graph.get("parameters", {}).get("target_suppression_radius", 2))
    duplicate_neighbourhoods = 0
    by_source: dict[int, list[int]] = {}
    for edge in jumps:
        by_source.setdefault(int(edge["source"]), []).append(int(edge["target"]))
    for targets in by_source.values():
        ordered = sorted(targets)
        duplicate_neighbourhoods += sum(right - left <= radius for left, right in zip(ordered[:-1], ordered[1:]))
    density = len(jumps) / max(1, beat_count)
    coverage = len(sources) / max(1, beat_count)
    median_span = float(np.median(spans)) if spans else 0.0
    within_two_bars = sum(span <= meter * 2 for span in spans) / max(1, len(spans))
    reverse_edges = sum(int(edge["target"]) < int(edge["source"]) for edge in jumps)
    checks = {
        "density_at_least_0_5": density >= 0.5,
        "source_coverage_at_least_25_percent": coverage >= 0.25,
        "median_span_at_least_four_bars": median_span >= meter * 4,
        "within_two_bars_below_35_percent": within_two_bars < 0.35,
        "strict_meter_edges_valid": invalid_meter == 0,
        "target_neighbourhoods_unique": duplicate_neighbourhoods == 0,
        "has_reverse_extension_edge": reverse_edges > 0,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "measurements": {
            "branches_per_beat": density,
            "beats_with_branches_fraction": coverage,
            "median_span_beats": median_span,
            "four_bars_beats": meter * 4,
            "within_two_bars_fraction": within_two_bars,
            "invalid_meter_edges": invalid_meter,
            "duplicate_target_neighbourhoods": duplicate_neighbourhoods,
            "reverse_edges": reverse_edges,
        },
    }


def summarize_listening(
    ratings_documents: list[tuple[str, dict[str, Any]]],
    paired_documents: list[tuple[str, dict[str, Any], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Aggregate completed five-point ratings and expose pending release gates."""
    scored: list[tuple[str, dict[str, Any]]] = []
    required = (
        "timing",
        "harmonic_continuity",
        "timbral_continuity",
        "loudness_continuity",
        "vocal_phrase_damage",
        "overall",
    )
    total_items = 0
    for track_id, document in ratings_documents:
        for item in document.get("items", []):
            total_items += 1
            values = [item.get(key) for key in required]
            if all(isinstance(value, (int, float)) and 1 <= float(value) <= 5 for value in values):
                scored.append((track_id, item))
    overall = [float(item["overall"]) for _, item in scored]
    timing_one_by_track: dict[str, list[bool]] = {}
    for track_id, item in scored:
        timing_one_by_track.setdefault(track_id, []).append(float(item["timing"]) == 1.0)
    median_overall = float(median(overall)) if overall else None
    accepted_fraction = sum(value >= 3 for value in overall) / len(overall) if overall else None
    maximum_timing_one = max(
        (sum(values) / len(values) for values in timing_one_by_track.values()),
        default=None,
    )
    paired_total = 0
    paired_scored = 0
    boundary_not_worse = 0
    for _, manifest, ratings in paired_documents or []:
        assignments = {item["pair_id"]: item["blind_assignment"] for item in manifest.get("items", [])}
        paired_total += len(assignments)
        for item in ratings.get("items", []):
            preference = str(item.get("preferred", "")).strip().lower()
            if preference not in {"a", "b", "tie"} or item.get("pair_id") not in assignments:
                continue
            paired_scored += 1
            if preference == "tie" or assignments[item["pair_id"]][preference] == "boundary":
                boundary_not_worse += 1
    boundary_not_worse_fraction = boundary_not_worse / paired_scored if paired_scored else None
    gates = {
        "median_overall_at_least_3_5": None if median_overall is None else median_overall >= 3.5,
        "at_least_80_percent_overall_3_or_better": None if accepted_fraction is None else accepted_fraction >= 0.8,
        "no_sample_over_10_percent_timing_1": None if maximum_timing_one is None else maximum_timing_one <= 0.1,
        "boundary_ties_or_improves_70_percent": (
            None if boundary_not_worse_fraction is None else boundary_not_worse_fraction >= 0.7
        ),
    }
    complete = (
        total_items > 0
        and len(scored) == total_items
        and paired_total > 0
        and paired_scored == paired_total
        and all(value is not None for value in gates.values())
    )
    return {
        "status": "complete" if complete else "pending",
        "total_items": total_items,
        "scored_items": len(scored),
        "median_overall": median_overall,
        "overall_3_or_better_fraction": accepted_fraction,
        "maximum_sample_timing_1_fraction": maximum_timing_one,
        "paired": {
            "total_items": paired_total,
            "scored_items": paired_scored,
            "boundary_tie_or_win_fraction": boundary_not_worse_fraction,
        },
        "gates": gates,
        "notes": [
            "Human scores are required; automated metrics do not satisfy listening acceptance.",
            "Paired ratings are blinded by label; the manifest retains the deterministic assignment for aggregation.",
        ],
    }


def _environment_metadata() -> dict[str, Any]:
    dependencies: dict[str, str] = {}
    for package in ("numpy", "scipy", "soundfile", "matplotlib", "jsonschema"):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            dependencies[package] = "unavailable"
    revision = "unavailable"
    dirty: bool | None = None
    try:
        revision_result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parents[1],
            capture_output=True,
            text=True,
            check=True,
        )
        revision = revision_result.stdout.strip()
        dirty_result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=Path(__file__).parents[1],
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = bool(dirty_result.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "tonelab_version": __version__,
        "git_revision": revision,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "dependencies": dependencies,
    }


def _slug(path: Path) -> str:
    value = "".join(character.lower() if character.isalnum() else "-" for character in path.stem)
    return "-".join(part for part in value.split("-") if part)[:80] or "track"


def _timed(stages: dict[str, Any], name: str, action: Callable[[], Any]) -> Any:
    start = perf_counter()
    try:
        result = action()
    except Exception:
        stages[name] = {"status": "failed", "seconds": perf_counter() - start}
        raise
    stages[name] = {"status": "complete", "seconds": perf_counter() - start}
    return result


def _reuse_or_run(
    path: Path,
    stages: dict[str, Any],
    stage_name: str,
    resume: bool,
    loader: Callable[[Path], Any],
    action: Callable[[], Any],
) -> Any:
    if resume and path.exists():
        result = loader(path)
        previous = stages.get(stage_name, {})
        stages[stage_name] = {**previous, "status": "reused", "reused": True}
        stages[stage_name].setdefault("seconds", 0.0)
        return result
    return _timed(stages, stage_name, action)


def _ratings_documents(tracks: list[dict[str, Any]], output: Path) -> list[tuple[str, dict[str, Any]]]:
    documents: list[tuple[str, dict[str, Any]]] = []
    for track in tracks:
        relative = track.get("outputs", {}).get("ratings")
        if relative:
            path = output / relative
            if path.exists():
                documents.append((str(track.get("track_id", track.get("source_filename"))), read_json(path)))
    return documents


def _paired_documents(
    tracks: list[dict[str, Any]], output: Path
) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    documents: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for track in tracks:
        outputs = track.get("outputs", {})
        manifest_relative = outputs.get("paired_auditions")
        ratings_relative = outputs.get("paired_ratings")
        if manifest_relative and ratings_relative:
            manifest_path = output / manifest_relative / "manifest.json"
            ratings_path = output / ratings_relative
            if manifest_path.exists() and ratings_path.exists():
                documents.append(
                    (
                        str(track.get("track_id", track.get("source_filename"))),
                        read_json(manifest_path),
                        read_json(ratings_path),
                    )
                )
    return documents


def _write_markdown(path: Path, manifest: dict[str, Any]) -> None:
    tracks = manifest["tracks"]
    lines = [
        "# ToneLab benchmark report",
        "",
        f"Generated: {manifest['updated_utc']}",
        f"Profile: `{manifest['config']['profile']}`",
        f"Git revision: `{manifest['environment']['git_revision']}` (dirty: {manifest['environment']['git_dirty']})",
        "",
        "| Track | Status | Beats | BPM | Meter conf. | Branches/beat | Median span | Graph gates | Warnings |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for track in tracks:
        metrics = track.get("metrics", {})
        gates = track.get("graph_gates", {})
        measurements = gates.get("measurements", {})
        lines.append(
            "| {name} | {status} | {beats} | {tempo} | {meter_conf} | {density} | {span} | {gates} | {warnings} |".format(
                name=track.get("source_filename", "unknown").replace("|", "\\|"),
                status=track.get("status", "unknown"),
                beats=metrics.get("beats", "—"),
                tempo=f"{metrics['tempo']:.2f}" if isinstance(metrics.get("tempo"), (int, float)) else "—",
                meter_conf=f"{metrics['meter_confidence']:.3f}" if isinstance(metrics.get("meter_confidence"), (int, float)) else "—",
                density=f"{measurements['branches_per_beat']:.2f}" if isinstance(measurements.get("branches_per_beat"), (int, float)) else "—",
                span=f"{measurements['median_span_beats']:.1f}" if isinstance(measurements.get("median_span_beats"), (int, float)) else "—",
                gates="pass" if gates.get("passed") else "review",
                warnings=len(track.get("warnings", [])),
            )
        )
    listening = manifest["listening"]
    lines.extend(
        [
            "",
            "## Listening acceptance",
            "",
            f"Status: **{listening['status']}** · {listening['scored_items']}/{listening['total_items']} transition ratings completed.",
            f"Paired boundary/whole evidence: {listening['paired']['scored_items']}/{listening['paired']['total_items']} preferences completed.",
            "",
            "Human listening remains required before transition-quality release gates can pass.",
            "",
            "## Failures",
            "",
        ]
    )
    failures = [track for track in tracks if track.get("status") == "failed"]
    if failures:
        lines.extend(f"- `{track['source_filename']}`: {track.get('error', 'unknown error')}" for track in failures)
    else:
        lines.append("No benchmark workflow failures.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _checkpoint(output: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["listening"] = summarize_listening(
        _ratings_documents(manifest["tracks"], output),
        _paired_documents(manifest["tracks"], output),
    )
    manifest["summary"] = {
        "tracks_total": len(manifest["tracks"]),
        "tracks_complete": sum(track.get("status") == "complete" for track in manifest["tracks"]),
        "tracks_failed": sum(track.get("status") == "failed" for track in manifest["tracks"]),
        "graph_gates_passed": sum(track.get("graph_gates", {}).get("passed") is True for track in manifest["tracks"]),
    }
    finalize_artifact(manifest, "benchmark_manifest", BENCHMARK_SCHEMA_VERSION)
    write_json(output / "manifest.json", manifest)
    _write_markdown(output / "report.md", manifest)


def run_benchmark(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    config: BenchmarkConfig | None = None,
    resume: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Run or resume the complete local corpus workflow without hiding failures."""
    config = config or BenchmarkConfig()
    config.validate()
    engine_profile = (
        ResolvedProfile(config.profile, config.resolved_profile)
        if config.resolved_profile is not None
        else load_profile(config.profile)
    )
    sources = discover_audio_files(source_dir)
    if not sources:
        raise ValueError(f"No supported audio files found in {source_dir}")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and resume and not force:
        manifest = read_json(manifest_path)
        requested_config = config.to_dict()
        legacy_config = dict(requested_config)
        legacy_config.pop("resolved_profile", None)
        if manifest.get("config") not in (requested_config, legacy_config):
            raise ValueError("Existing benchmark configuration differs; choose a new output directory or pass --force")
        manifest["config"] = requested_config
    else:
        if manifest_path.exists() and not force:
            raise FileExistsError(f"Benchmark output already exists: {manifest_path}. Use --resume or --force.")
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "environment": _environment_metadata(),
            "config": config.to_dict(),
            "source_directory": str(Path(source_dir).resolve()),
            "tracks": [],
            "listening": {},
            "summary": {},
        }
    existing = {track.get("source_filename"): track for track in manifest.get("tracks", [])}
    manifest["tracks"] = []
    for source in sources:
        track = existing.get(source.name, {"source_filename": source.name}) if resume and not force else {"source_filename": source.name}
        manifest["tracks"].append(track)
        track_dir = output / _slug(source)
        track_dir.mkdir(parents=True, exist_ok=True)
        analysis_path = track_dir / "analysis.json"
        graph_path = track_dir / "graph.json"
        stages: dict[str, Any] = dict(track.get("stages", {}))
        track.update({"status": "running", "stages": stages, "outputs": {}})
        try:
            analysis = _reuse_or_run(
                analysis_path,
                stages,
                "analysis",
                resume and not force,
                read_json,
                lambda: analyze_to_file(source, analysis_path, **engine_profile.analysis_kwargs()),
            )
            analysis_errors = check_analysis(analysis)
            if analysis_errors:
                raise ValueError("analysis validation failed: " + "; ".join(analysis_errors[:10]))
            graph = _reuse_or_run(
                graph_path,
                stages,
                "graph",
                resume and not force,
                read_json,
                lambda: build_graph_file(
                    analysis_path,
                    graph_path,
                    engine_profile.graph_config(target_branches=config.target_branches),
                ),
            )
            graph_errors = check_graph(graph, analysis)
            if graph_errors:
                raise ValueError("graph validation failed: " + "; ".join(graph_errors[:10]))
            track["track_id"] = analysis["source_fingerprint"]["value"]
            track["source_fingerprint"] = analysis["source_fingerprint"]
            confidences = [float(beat["confidence"]) for beat in analysis["beats"]]
            track["metrics"] = {
                "duration_seconds": float(analysis["track"]["duration"]),
                "beats": len(analysis["beats"]),
                "tempo": float(analysis["track"]["tempo"]),
                "tempo_confidence": float(analysis["track"]["tempo_confidence"]),
                "meter": int(analysis["track"]["meter"]),
                "meter_confidence": float(analysis["track"]["meter_confidence"]),
                "median_beat_confidence": float(np.median(confidences)) if confidences else 0.0,
            }
            track["graph_gates"] = graph_quality_gates(analysis, graph)
            track["warnings"] = list(dict.fromkeys([*analysis.get("warnings", []), *graph.get("warnings", [])]))
            track["outputs"].update(
                {
                    "analysis": str(analysis_path.relative_to(output)),
                    "graph": str(graph_path.relative_to(output)),
                }
            )
            if config.include_diagnostics:
                diagnostics_dir = track_dir / "diagnostics"
                report_path = diagnostics_dir / "report.json"
                _reuse_or_run(
                    report_path,
                    stages,
                    "diagnostics",
                    resume and not force,
                    read_json,
                    lambda: create_diagnostics(source, analysis, graph, diagnostics_dir),
                )
                track["outputs"]["diagnostics"] = str(diagnostics_dir.relative_to(output))
            if config.include_auditions:
                auditions_dir = track_dir / "auditions"
                manifest_output = auditions_dir / "manifest.json"
                _reuse_or_run(
                    manifest_output,
                    stages,
                    "auditions",
                    resume and not force,
                    read_json,
                    lambda: create_auditions(
                        source,
                        analysis,
                        graph,
                        auditions_dir,
                        best=config.auditions_per_stratum,
                        median=config.auditions_per_stratum,
                        worst=config.auditions_per_stratum,
                    ),
                )
                track["outputs"]["auditions"] = str(auditions_dir.relative_to(output))
                track["outputs"]["ratings"] = str((auditions_dir / "ratings-template.json").relative_to(output))
                paired_dir = track_dir / "paired-auditions-1.1"
                paired_manifest = paired_dir / "manifest.json"
                _reuse_or_run(
                    paired_manifest,
                    stages,
                    "paired_auditions",
                    resume and not force,
                    read_json,
                    lambda: create_paired_auditions(
                        source,
                        analysis,
                        graph,
                        paired_dir,
                        best=config.auditions_per_stratum,
                        median=config.auditions_per_stratum,
                        worst=config.auditions_per_stratum,
                    ),
                )
                track["outputs"]["paired_auditions"] = str(paired_dir.relative_to(output))
                track["outputs"]["paired_ratings"] = str(
                    (paired_dir / "paired-ratings-template.json").relative_to(output)
                )
            rendered_plans: list[dict[str, Any]] = []
            if config.include_mixes:
                mixes_dir = track_dir / "mixes"
                mixes_dir.mkdir(parents=True, exist_ok=True)
                for seed in config.seeds:
                    wav_path = mixes_dir / f"seed-{seed}.wav"
                    plan_path = mixes_dir / f"seed-{seed}-plan.json"
                    stage_name = f"mix_seed_{seed}"
                    if resume and not force and wav_path.exists() and plan_path.exists():
                        plan = read_json(plan_path)
                        previous = stages.get(stage_name, {})
                        stages[stage_name] = {**previous, "status": "reused", "reused": True}
                        stages[stage_name].setdefault("seconds", 0.0)
                    else:
                        plan, _ = _timed(
                            stages,
                            stage_name,
                            lambda seed=seed, wav_path=wav_path, plan_path=plan_path: render_remix_files(
                                source,
                                analysis_path,
                                graph_path,
                                minutes=config.mix_minutes,
                                seed=seed,
                                output_path=wav_path,
                                plan_path=plan_path,
                                **engine_profile.render_kwargs(),
                            ),
                        )
                    plan_errors = check_plan(plan, analysis, graph)
                    if plan_errors:
                        raise ValueError(f"seed {seed} plan validation failed: " + "; ".join(plan_errors[:10]))
                    rendered_plans.append(plan)
                track["outputs"]["mixes"] = str(mixes_dir.relative_to(output))
            if config.include_reliability_render:
                duration_label = f"{config.reliability_minutes:g}"
                reliability_wav = track_dir / f"reliability-{duration_label}-minute.wav"
                reliability_plan = track_dir / f"reliability-{duration_label}-minute-plan.json"
                if resume and not force and reliability_wav.exists() and reliability_plan.exists():
                    long_plan = read_json(reliability_plan)
                    previous = stages.get("reliability_render", {})
                    stages["reliability_render"] = {**previous, "status": "reused", "reused": True}
                    stages["reliability_render"].setdefault("seconds", 0.0)
                else:
                    long_plan, _ = _timed(
                        stages,
                        "reliability_render",
                        lambda: render_remix_files(
                            source,
                            analysis_path,
                            graph_path,
                            minutes=config.reliability_minutes,
                            seed=42,
                            output_path=reliability_wav,
                            plan_path=reliability_plan,
                            **engine_profile.render_kwargs(),
                        ),
                    )
                plan_errors = check_plan(long_plan, analysis, graph)
                if plan_errors:
                    raise ValueError("reliability plan validation failed: " + "; ".join(plan_errors[:10]))
                track["outputs"]["reliability_render"] = str(reliability_wav.relative_to(output))
            track["reliability"] = {
                "analysis_valid": True,
                "graph_valid": True,
                "rendered_plan_ids_distinct_across_seeds": (
                    None if len(rendered_plans) < 2 else len({plan.get("artifact_id") for plan in rendered_plans}) > 1
                ),
                "requested_render_minutes": config.reliability_minutes if config.include_reliability_render else None,
            }
            track["status"] = "complete"
            track.pop("error", None)
        except Exception as exc:
            track["status"] = "failed"
            track["error"] = f"{type(exc).__name__}: {exc}"
        _checkpoint(output, manifest)
    _checkpoint(output, manifest)
    return manifest
