"""Command-line interface for the complete local workflow."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from .analyze import analyze_to_file
from .audition import create_auditions
from .diagnostics import create_diagnostics
from .graph_builder import GraphConfig, build_graph_file
from .render_remix import render_remix_files
from .rhythm import BACKENDS
from .rhythm_compare import compare_rhythm_backends_file
from .schema import (
    PLAN_SCHEMA_VERSION,
    check_analysis,
    check_graph,
    check_plan,
    ensure_output_available,
    finalize_artifact,
    read_json,
    write_json,
)
from .serve import serve_visualizer
from .similarity import compare_beats
from .traversal import make_plan


def _edge_pair(value: str) -> tuple[int, int]:
    try:
        source, target = value.split(":", maxsplit=1)
        return int(source), int(target)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("edge must be SOURCE:TARGET, for example 32:104") from exc


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tonelab", description="Local Infinite Jukebox-style analysis and remix engine")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="Analyze a local audio file")
    analyze.add_argument("input_audio")
    analyze.add_argument("--out", required=True)
    analyze.add_argument("--analysis-sample-rate", type=int, default=22_050)
    analyze.add_argument("--rhythm-backend", choices=BACKENDS, default="builtin")
    analyze.add_argument("--tempo", type=float, help="Force an exact BPM grid")
    analyze.add_argument("--meter", type=int, help="Force beats per bar (2-12)")
    analyze.add_argument("--first-downbeat", type=float, help="Assign the closest beat to this time in seconds")
    analyze.add_argument("--force", action="store_true")

    graph = subparsers.add_parser("build-graph", help="Build a scored beat-transition graph")
    graph.add_argument("analysis")
    graph.add_argument("--out", required=True)
    graph.add_argument("--threshold", type=float)
    graph.add_argument("--target-branches", type=float, default=1.2)
    graph.add_argument("--min-separation", type=int, default=8)
    graph.add_argument("--max-branches", type=int, default=4)
    graph.add_argument("--target-suppression-radius", type=int, default=2)
    graph.add_argument("--reverse-only", action="store_true")
    graph.add_argument("--allow-meter-mismatch", action="store_true")
    graph.add_argument("--force", action="store_true")

    render = subparsers.add_parser("render-remix", help="Render a seeded remix WAV and optional edit plan")
    render.add_argument("input_audio")
    render.add_argument("analysis")
    render.add_argument("graph")
    render.add_argument("--minutes", type=float, required=True)
    render.add_argument("--seed", type=int, default=42)
    render.add_argument("--out", required=True)
    render.add_argument("--plan-out")
    render.add_argument("--crossfade-ms", type=float, default=10.0)
    render.add_argument("--boundary-mode", choices=("adaptive", "fixed", "hard"), default="adaptive")
    render.add_argument("--minimum-crossfade-ms", type=float, default=4.0)
    render.add_argument("--maximum-crossfade-ms", type=float, default=30.0)
    render.add_argument("--cut-search-ms", type=float, default=3.0)
    render.add_argument("--maximum-entry-gain-db", type=float, default=3.0)
    render.add_argument("--allow-source-mismatch", action="store_true")
    render.add_argument("--force", action="store_true")

    make_plan_parser = subparsers.add_parser("make-plan", help="Create an abstract seeded beat/edge decision plan")
    make_plan_parser.add_argument("analysis")
    make_plan_parser.add_argument("graph")
    duration_group = make_plan_parser.add_mutually_exclusive_group(required=True)
    duration_group.add_argument("--seconds", type=float)
    duration_group.add_argument("--minutes", type=float)
    make_plan_parser.add_argument("--seed", type=int, default=42)
    make_plan_parser.add_argument("--out", required=True)
    make_plan_parser.add_argument("--force", action="store_true")

    diagnostics = subparsers.add_parser("diagnostics", help="Create audible/visual quality diagnostics")
    diagnostics.add_argument("input_audio")
    diagnostics.add_argument("analysis")
    diagnostics.add_argument("graph")
    diagnostics.add_argument("--out-dir", required=True)
    diagnostics.add_argument("--force", action="store_true")

    compare = subparsers.add_parser("compare-beats", help="Inspect every whole-beat and boundary distance component")
    compare.add_argument("analysis")
    compare.add_argument("source", type=int)
    compare.add_argument("target", type=int)
    compare.add_argument("--allow-meter-mismatch", action="store_true")

    audition = subparsers.add_parser("audition", help="Render selected and ranked transition context clips")
    audition.add_argument("input_audio")
    audition.add_argument("analysis")
    audition.add_argument("graph")
    audition.add_argument("--edge", action="append", default=[], type=_edge_pair)
    audition.add_argument("--best", type=int, default=0)
    audition.add_argument("--median", type=int, default=0)
    audition.add_argument("--worst", type=int, default=0)
    audition.add_argument("--context-beats", type=int, default=2)
    audition.add_argument("--crossfade-ms", type=float, default=10.0)
    audition.add_argument("--out-dir", required=True)
    audition.add_argument("--allow-source-mismatch", action="store_true")
    audition.add_argument("--force", action="store_true")

    compare_rhythm = subparsers.add_parser("compare-rhythm", help="Compare local rhythm backends on one source")
    compare_rhythm.add_argument("input_audio")
    compare_rhythm.add_argument("--backends", default=",".join(BACKENDS), help="Comma-separated backend names")
    compare_rhythm.add_argument("--out", required=True)
    compare_rhythm.add_argument("--force", action="store_true")

    validate = subparsers.add_parser("validate", help="Validate an analysis and optional graph")
    validate.add_argument("analysis")
    validate.add_argument("graph", nargs="?")
    validate.add_argument("plan", nargs="?")

    serve = subparsers.add_parser("serve", help="Serve the packaged browser visualiser on loopback")
    serve.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "analyze":
        ensure_output_available(args.out, force=args.force)
        result = analyze_to_file(
            args.input_audio,
            args.out,
            analysis_sample_rate=args.analysis_sample_rate,
            rhythm_backend=args.rhythm_backend,
            tempo=args.tempo,
            meter=args.meter,
            first_downbeat=args.first_downbeat,
        )
        print(json.dumps({"out": str(Path(args.out).resolve()), "beats": len(result["beats"]), "tempo": result["track"]["tempo"], "meter": result["track"]["meter"], "rhythm_backend": result["track"]["rhythm_backend"], "warnings": result["warnings"]}, indent=2))
    elif args.command == "build-graph":
        ensure_output_available(args.out, force=args.force)
        config = GraphConfig(
            threshold=args.threshold,
            target_branches=args.target_branches,
            min_separation=args.min_separation,
            max_branches_per_beat=args.max_branches,
            target_suppression_radius=args.target_suppression_radius,
            reverse_only=args.reverse_only,
            allow_meter_mismatch=args.allow_meter_mismatch,
        )
        result = build_graph_file(args.analysis, args.out, config)
        print(json.dumps({"out": str(Path(args.out).resolve()), **result["statistics"], "warnings": result["warnings"]}, indent=2))
    elif args.command == "render-remix":
        ensure_output_available(args.out, force=args.force)
        if args.plan_out:
            ensure_output_available(args.plan_out, force=args.force)
        plan, rendered = render_remix_files(
            args.input_audio,
            args.analysis,
            args.graph,
            minutes=args.minutes,
            seed=args.seed,
            output_path=args.out,
            plan_path=args.plan_out,
            crossfade_ms=args.crossfade_ms,
            boundary_mode=args.boundary_mode,
            minimum_crossfade_ms=args.minimum_crossfade_ms,
            maximum_crossfade_ms=args.maximum_crossfade_ms,
            cut_search_ms=args.cut_search_ms,
            maximum_entry_gain_db=args.maximum_entry_gain_db,
            allow_source_mismatch=args.allow_source_mismatch,
        )
        transitions = [item["transition_render"] for item in plan["decisions"] if "transition_render" in item]
        treated = [item for item in transitions if item["edge_type"] != "sequential"]
        print(json.dumps({
            "out": str(Path(args.out).resolve()),
            "plan_out": args.plan_out,
            "decisions": len(plan["decisions"]),
            "rendered_samples": len(rendered),
            "jump_transitions": len(treated),
            "crossfade_ms": {
                "min": min((item["crossfade_ms"] for item in treated), default=0.0),
                "max": max((item["crossfade_ms"] for item in treated), default=0.0),
            },
            "adjusted_cuts": sum(bool(item["source_adjustment_samples"] or item["target_adjustment_samples"]) for item in treated),
            "entry_gain_ramps": sum(abs(item["target_entry_gain_db"]) > 1e-9 for item in treated),
            "safety_gain_db": plan["render"]["safety_gain_db"],
        }, indent=2))
    elif args.command == "make-plan":
        ensure_output_available(args.out, force=args.force)
        analysis = read_json(args.analysis)
        graph = read_json(args.graph)
        errors = [*check_analysis(analysis), *check_graph(graph, analysis)]
        if errors:
            raise ValueError("Invalid linked artifacts: " + "; ".join(errors[:10]))
        duration_seconds = args.seconds if args.seconds is not None else args.minutes * 60.0
        plan = make_plan(analysis, graph, duration_seconds, seed=args.seed)
        plan["created_utc"] = datetime.now(timezone.utc).isoformat()
        finalize_artifact(plan, "plan", PLAN_SCHEMA_VERSION)
        plan_errors = check_plan(plan, analysis, graph)
        if plan_errors:
            raise ValueError("Invalid generated plan: " + "; ".join(plan_errors[:10]))
        write_json(args.out, plan)
        print(json.dumps({"out": str(Path(args.out).resolve()), "artifact_id": plan["artifact_id"], "stage": plan["stage"], "decisions": len(plan["decisions"]), "actual_duration": plan["actual_duration"]}, indent=2))
    elif args.command == "diagnostics":
        diagnostic_output = Path(args.out_dir)
        if diagnostic_output.exists() and any(diagnostic_output.iterdir()) and not args.force:
            raise FileExistsError(f"Diagnostic directory is not empty: {args.out_dir}. Pass --force to replace files.")
        report = create_diagnostics(args.input_audio, read_json(args.analysis), read_json(args.graph), args.out_dir)
        print(json.dumps({"out_dir": str(Path(args.out_dir).resolve()), **report}, indent=2))
    elif args.command == "compare-beats":
        result = compare_beats(
            read_json(args.analysis),
            args.source,
            args.target,
            allow_meter_mismatch=args.allow_meter_mismatch,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.command == "audition":
        audition_output = Path(args.out_dir)
        if audition_output.exists() and any(audition_output.iterdir()) and not args.force:
            raise FileExistsError(f"Audition directory is not empty: {args.out_dir}. Pass --force to replace files.")
        manifest = create_auditions(
            args.input_audio,
            read_json(args.analysis),
            read_json(args.graph),
            args.out_dir,
            explicit=args.edge,
            best=args.best,
            median=args.median,
            worst=args.worst,
            context_beats=args.context_beats,
            crossfade_ms=args.crossfade_ms,
            allow_source_mismatch=args.allow_source_mismatch,
        )
        print(json.dumps({"out_dir": str(audition_output.resolve()), "artifact_id": manifest["artifact_id"], "auditions": len(manifest["items"])}, indent=2))
    elif args.command == "compare-rhythm":
        ensure_output_available(args.out, force=args.force)
        backends = [item.strip() for item in args.backends.split(",") if item.strip()]
        result = compare_rhythm_backends_file(args.input_audio, args.out, backends)
        print(json.dumps({"out": str(Path(args.out).resolve()), "artifact_id": result["artifact_id"], "backends": result["backends"], "pairwise": result["pairwise"]}, indent=2))
    elif args.command == "validate":
        analysis = read_json(args.analysis)
        errors = check_analysis(analysis)
        graph = None
        if args.graph:
            graph = read_json(args.graph)
            errors.extend(check_graph(graph, analysis))
        if args.plan:
            if graph is None:
                errors.append("plan validation requires a graph artifact")
            else:
                errors.extend(check_plan(read_json(args.plan), analysis, graph))
        print(json.dumps({"valid": not errors, "errors": errors}, indent=2))
        if errors:
            raise SystemExit(1)
    elif args.command == "serve":
        if not 0 <= args.port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        serve_visualizer(args.port)
