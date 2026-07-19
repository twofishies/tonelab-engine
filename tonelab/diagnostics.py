"""Audible and visual validation artifacts plus quality warnings."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import os
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib-cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .audio import load_audio, write_audio
from .similarity import fit_stats, pairwise_distance_matrix


def _click_track(analysis: dict[str, Any], sample_rate: int) -> np.ndarray:
    duration = float(analysis["track"]["duration"])
    click = np.zeros((int(np.ceil(duration * sample_rate)), 1), dtype=np.float32)
    length = max(16, int(0.025 * sample_rate))
    envelope = np.exp(-np.linspace(0.0, 7.0, length))
    for beat in analysis["beats"]:
        start = int(round(float(beat["start"]) * sample_rate))
        beat_in_bar = beat.get("beat_in_bar")
        # Ambiguous beats (null bar projection) receive a distinct low click.
        frequency = 1760.0 if beat_in_bar == 0 else (1100.0 if beat_in_bar is not None else 880.0)
        tone = 0.65 * envelope * np.sin(2.0 * np.pi * frequency * np.arange(length) / sample_rate)
        end = min(len(click), start + length)
        if start < len(click):
            click[start:end, 0] += tone[: end - start]
    return click


def diagnostic_report(analysis: dict[str, Any], graph: dict[str, Any]) -> dict[str, Any]:
    beats = analysis["beats"]
    confidences = np.array([float(beat["confidence"]) for beat in beats])
    timbre = np.array([beat["descriptor"]["timbre"] for beat in beats], dtype=float)
    timbre_motion = float(np.median(np.linalg.norm(np.diff(timbre, axis=0), axis=1))) if len(timbre) > 1 else 0.0
    onset_confidence = float(np.median(confidences)) if len(confidences) else 0.0
    branches = int(graph["statistics"]["number_of_branches"])
    average = float(graph["statistics"]["average_branches_per_beat"])
    warnings = list(dict.fromkeys([*analysis.get("warnings", []), *graph.get("warnings", [])]))
    if timbre_motion > 8.0 and onset_confidence < 0.35:
        warnings.append("possible_lyric_heavy_transition_risk")
    regions = analysis.get("rhythm_regions") or []
    region_summary = [
        {
            "index": region["index"],
            "classification": region["classification"],
            "start": region["start"],
            "duration": region["duration"],
            "confidence": region["confidence"],
            "dominant": (region.get("dominant_hypothesis") or {}).get("label"),
        }
        for region in regions
    ]
    return {
        "number_of_beats": len(beats),
        "median_beat_confidence": onset_confidence,
        "tempo": analysis["track"]["tempo"],
        "tempo_confidence": analysis["track"]["tempo_confidence"],
        "meter": analysis["track"]["meter"],
        "meter_confidence": analysis["track"]["meter_confidence"],
        "meter_summary": analysis["track"].get("meter_summary"),
        "rhythm_regions": region_summary,
        "number_of_branches": branches,
        "average_branches_per_beat": average,
        "jump_graph_components": graph["statistics"]["jump_graph_components"],
        "longest_loop_estimate_beats": graph["statistics"]["longest_loop_estimate_beats"],
        "branch_distance_beats": graph["statistics"]["branch_distance_beats"],
        "warnings": warnings,
        "warning_notes": {
            "possible_lyric_heavy_transition_risk": "Coarse timbre-motion proxy only; the MVP has no vocal detector."
        },
    }


_REGION_COLOURS = {
    "metered": "#5b8db8",
    "ambiguous": "#9aa5ad",
    "polymetric": "#d1495b",
    "metric_crossover": "#ebac49",
}


def _plot_local_meter(analysis: dict[str, Any], output: Path) -> None:
    """Metre-posterior heatmap, hypothesis trajectories, regions, band support,
    and rhythmic novelty. Skipped entirely for legacy analyses."""
    rhythm = analysis.get("rhythm")
    regions = analysis.get("rhythm_regions")
    windows = (rhythm or {}).get("windows") or []
    if not rhythm or not windows:
        return
    labels = sorted({hypothesis["label"] for window in windows for hypothesis in window["hypotheses"]})
    label_index = {label: row for row, label in enumerate(labels)}
    times = [float(window["start"]) for window in windows]
    heatmap = np.zeros((len(labels), len(windows)))
    for column, window in enumerate(windows):
        for hypothesis in window["hypotheses"]:
            heatmap[label_index[hypothesis["label"]], column] = float(hypothesis["score"])

    fig, axis = plt.subplots(figsize=(14, max(4, 0.4 * len(labels))))
    image = axis.imshow(
        heatmap,
        origin="lower",
        aspect="auto",
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
        extent=(times[0], times[-1] if len(times) > 1 else times[0] + 1.0, -0.5, len(labels) - 0.5),
    )
    axis.set_yticks(range(len(labels)), labels)
    axis.set(xlabel="Time (s)", ylabel="Metre hypothesis", title="Metre-posterior heatmap (top-k window scores)")
    if regions:
        for region in regions:
            axis.axvline(float(region["start"]), color="white", alpha=0.6, linewidth=0.8, linestyle="--")
    fig.colorbar(image, ax=axis, label="Support")
    fig.tight_layout()
    fig.savefig(output / "meter-posterior-heatmap.png", dpi=140)
    plt.close(fig)

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(14, 7), sharex=True, height_ratios=(3, 1))
    strongest = sorted(labels, key=lambda label: -float(np.mean(heatmap[label_index[label]])))[:6]
    for label in strongest:
        top.plot(times, heatmap[label_index[label]], linewidth=1.1, label=label)
    if regions:
        seen: set[str] = set()
        for region in regions:
            classification = region["classification"]
            top.axvspan(
                float(region["start"]),
                float(region["start"]) + float(region["duration"]),
                color=_REGION_COLOURS.get(classification, "#9aa5ad"),
                alpha=0.12,
                label=classification if classification not in seen else None,
            )
            seen.add(classification)
    top.set(ylabel="Support", title="Metre hypothesis trajectories with region overlay")
    top.legend(loc="upper right", fontsize=8, ncols=2)
    bottom.plot(times, [float(window.get("novelty", 0.0)) for window in windows], color="#d1495b", linewidth=1.0)
    bottom.set(xlabel="Time (s)", ylabel="Novelty", title="Rhythmic novelty")
    fig.tight_layout()
    fig.savefig(output / "meter-trajectories.png", dpi=140)
    plt.close(fig)

    band_names = sorted({name for window in windows for name in window.get("band_support", {})})
    if band_names:
        fig, axis = plt.subplots(figsize=(14, 4))
        for name in band_names:
            axis.plot(
                times,
                [float(window.get("band_support", {}).get(name, 0.0)) for window in windows],
                linewidth=1.0,
                label=name,
            )
        axis.set(xlabel="Time (s)", ylabel="Support", title="Per-band support for the leading hypothesis")
        axis.legend(loc="upper right", fontsize=8, ncols=3)
        fig.tight_layout()
        fig.savefig(output / "meter-band-support.png", dpi=140)
        plt.close(fig)


def create_diagnostics(
    input_audio: str | Path,
    analysis: dict[str, Any],
    graph: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    audio, sample_rate = load_audio(input_audio, always_2d=True)
    mono = np.mean(audio, axis=1)
    write_audio(output / "beat-click.wav", _click_track(analysis, sample_rate), sample_rate)

    beat_times = np.array([float(beat["start"]) for beat in analysis["beats"]])
    stride = max(1, len(mono) // 200_000)
    waveform_times = np.arange(0, len(mono), stride) / sample_rate
    fig, axis = plt.subplots(figsize=(14, 4))
    axis.plot(waveform_times, mono[::stride], linewidth=0.35, color="#243447")
    for beat in analysis["beats"]:
        beat_in_bar = beat.get("beat_in_bar")
        colour = "#d1495b" if beat_in_bar == 0 else ("#5b8db8" if beat_in_bar is not None else "#9aa5ad")
        axis.axvline(float(beat["start"]), color=colour, alpha=0.35, linewidth=0.45)
    axis.set(xlabel="Time (s)", ylabel="Amplitude", title="Waveform with beat markers (red = downbeat, grey = ambiguous)")
    fig.tight_layout()
    fig.savefig(output / "waveform-beats.png", dpi=140)
    plt.close(fig)

    matrix = pairwise_distance_matrix(analysis["beats"], fit_stats(analysis["beats"]))
    similarity = 1.0 - np.clip(matrix, 0.0, 1.0)
    for filename, title in (
        ("beat-similarity.png", "Beat similarity matrix"),
        ("self-similarity.png", "Beat self-similarity / recurrence"),
    ):
        fig, axis = plt.subplots(figsize=(8, 7))
        image = axis.imshow(similarity, origin="lower", aspect="auto", cmap="magma", vmin=0.0, vmax=1.0)
        axis.set(xlabel="Beat", ylabel="Beat", title=title)
        fig.colorbar(image, ax=axis, label="Similarity")
        fig.tight_layout()
        fig.savefig(output / filename, dpi=140)
        plt.close(fig)

    spans = [abs(int(edge["target"]) - int(edge["source"])) for edge in graph["edges"] if edge.get("type") == "jump"]
    fig, axis = plt.subplots(figsize=(9, 4))
    if spans:
        axis.hist(spans, bins=min(40, max(5, int(np.sqrt(len(spans))))), color="#5b8db8", edgecolor="white")
    axis.set(xlabel="Absolute jump distance (beats)", ylabel="Branches", title="Branch distance histogram")
    fig.tight_layout()
    fig.savefig(output / "branch-distance-histogram.png", dpi=140)
    plt.close(fig)

    _plot_local_meter(analysis, output)

    report = diagnostic_report(analysis, graph)
    with (output / "report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return report
