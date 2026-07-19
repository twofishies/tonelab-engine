"""Local, plural, uncertainty-preserving metre analysis over a stable pulse grid.

Terminology used throughout this module:

- pulse: the tracked beat grid produced by the existing rhythm backends.
- tactus: the perceptually dominant beat level (pulse, half, or double).
- metre hypothesis: a proposed grouping of pulses (simple cycle or additive
  groups such as 4+3). A cycle length never uniquely determines its grouping,
  so groups are preserved explicitly.
- metric region: a time interval with relatively stable hypothesis support,
  classified as ``metered``, ``ambiguous``, ``polymetric`` or
  ``metric_crossover``.

The implementation is deliberately transparent: multiband spectral-flux
accents sampled at pulses, template correlation over sliding windows at two
temporal scales, and a Viterbi decode with an explicit ambiguous state and
novelty-modulated transition penalties. No opaque learned models are used.
The engine estimates plausible rhythmic interpretations; it does not produce
authoritative musicological transcription.

Complexity: O(windows x templates x bands) for scoring plus
O(windows x states^2) for decoding; both are linear in track length.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from .features import EPSILON, FrameFeatures


LOCAL_METER_METHOD = "local-multiband-meter-v1"

DEFAULT_BAND_EDGES_HZ = (140.0, 500.0, 2500.0)
BAND_NAMES = ("low", "low_mid", "mid", "high", "full")
DEFAULT_SIMPLE_CYCLES = (2, 3, 4, 5, 6, 7, 8, 10, 12)
DEFAULT_ADDITIVE_TEMPLATES = (
    "2+2+3",
    "3+2+2",
    "4+3",
    "3+4",
    "3+2",
    "2+3",
    "3+3+2",
    "2+3+3",
    "3+2+3",
    "4+4+3+3+3+3",
)


@dataclass(slots=True)
class LocalMeterConfig:
    """Versioned, fully explicit configuration for local metre analysis."""

    enabled: bool = True
    band_edges_hz: tuple[float, ...] = DEFAULT_BAND_EDGES_HZ
    short_window_pulses: int = 20
    long_window_pulses: int = 48
    window_hop_pulses: int = 4
    top_k: int = 5
    simple_cycles: tuple[int, ...] = DEFAULT_SIMPLE_CYCLES
    additive_templates: tuple[str, ...] = DEFAULT_ADDITIVE_TEMPLATES
    complexity_penalty: float = 0.02
    cycle_length_penalty: float = 0.004
    transition_penalty: float = 0.35
    min_region_pulses: int = 16
    crossover_margin: float = 0.08
    ambiguity_threshold: float = 0.12
    polymetric_support_threshold: float = 0.75
    rhythm_novelty_weight: float = 0.35

    @classmethod
    def from_mapping(cls, values: dict[str, Any] | None) -> "LocalMeterConfig":
        if not values:
            return cls()
        return cls(
            enabled=bool(values.get("enabled", True)),
            band_edges_hz=tuple(float(v) for v in values.get("band_edges_hz", DEFAULT_BAND_EDGES_HZ)),
            short_window_pulses=int(values.get("short_window_pulses", 20)),
            long_window_pulses=int(values.get("long_window_pulses", 48)),
            window_hop_pulses=int(values.get("window_hop_pulses", 4)),
            top_k=int(values.get("top_k", 5)),
            simple_cycles=tuple(int(v) for v in values.get("simple_cycles", DEFAULT_SIMPLE_CYCLES)),
            additive_templates=tuple(str(v) for v in values.get("additive_templates", DEFAULT_ADDITIVE_TEMPLATES)),
            complexity_penalty=float(values.get("complexity_penalty", 0.02)),
            cycle_length_penalty=float(values.get("cycle_length_penalty", 0.004)),
            transition_penalty=float(values.get("transition_penalty", 0.35)),
            min_region_pulses=int(values.get("min_region_pulses", 16)),
            crossover_margin=float(values.get("crossover_margin", 0.08)),
            ambiguity_threshold=float(values.get("ambiguity_threshold", 0.12)),
            polymetric_support_threshold=float(values.get("polymetric_support_threshold", 0.75)),
            rhythm_novelty_weight=float(values.get("rhythm_novelty_weight", 0.35)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "band_edges_hz": list(self.band_edges_hz),
            "short_window_pulses": self.short_window_pulses,
            "long_window_pulses": self.long_window_pulses,
            "window_hop_pulses": self.window_hop_pulses,
            "top_k": self.top_k,
            "simple_cycles": list(self.simple_cycles),
            "additive_templates": list(self.additive_templates),
            "complexity_penalty": self.complexity_penalty,
            "cycle_length_penalty": self.cycle_length_penalty,
            "transition_penalty": self.transition_penalty,
            "min_region_pulses": self.min_region_pulses,
            "crossover_margin": self.crossover_margin,
            "ambiguity_threshold": self.ambiguity_threshold,
            "polymetric_support_threshold": self.polymetric_support_threshold,
            "rhythm_novelty_weight": self.rhythm_novelty_weight,
        }


@dataclass(frozen=True, slots=True)
class MeterTemplate:
    label: str
    cycle: int
    groups: tuple[int, ...]

    def weights(self) -> np.ndarray:
        """Accent weight per pulse position: 1.0 downbeat, 0.6 group starts,
        secondary 0.5 mid-cycle accent for undivided even cycles, 0.1 floor."""
        w = np.full(self.cycle, 0.1)
        offset = 0
        for group in self.groups:
            w[offset] = 0.6
            offset += group
        w[0] = 1.0
        if len(self.groups) == 1 and self.cycle % 2 == 0 and self.cycle >= 4:
            w[self.cycle // 2] = max(w[self.cycle // 2], 0.5)
        return w


def parse_templates(config: LocalMeterConfig) -> list[MeterTemplate]:
    templates: list[MeterTemplate] = []
    seen: set[str] = set()
    for cycle in config.simple_cycles:
        if cycle < 2:
            raise ValueError("simple metre cycles must contain at least 2 pulses")
        label = str(cycle)
        if label not in seen:
            templates.append(MeterTemplate(label, cycle, (cycle,)))
            seen.add(label)
    for text in config.additive_templates:
        parts = tuple(int(item) for item in text.split("+"))
        if not parts or any(part < 1 for part in parts):
            raise ValueError(f"Invalid additive template {text!r}")
        label = "+".join(str(part) for part in parts)
        if label not in seen:
            templates.append(MeterTemplate(label, int(sum(parts)), parts))
            seen.add(label)
    return templates


def multiband_onsets(frames: FrameFeatures, config: LocalMeterConfig) -> dict[str, np.ndarray]:
    """Per-band spectral-flux onset envelopes reusing the shared STFT frames."""
    edges = (0.0, *config.band_edges_hz, float("inf"))
    log_magnitude = np.log1p(100.0 * frames.magnitude)
    result: dict[str, np.ndarray] = {}
    for index, name in enumerate(BAND_NAMES):
        if name == "full":
            band = log_magnitude
        else:
            mask = (frames.frequencies >= edges[index]) & (frames.frequencies < edges[index + 1])
            if not np.any(mask):
                result[name] = np.zeros(frames.magnitude.shape[1])
                continue
            band = log_magnitude[mask]
        flux = np.sqrt(np.mean(np.maximum(0.0, np.diff(band, axis=1, prepend=band[:, :1])) ** 2, axis=0))
        local_mean = uniform_filter1d(flux, size=9, mode="nearest")
        onset = np.maximum(0.0, flux - local_mean)
        onset = gaussian_filter1d(onset, sigma=1.0)
        scale = np.percentile(onset, 95) if np.any(onset) else 1.0
        result[name] = np.clip(onset / max(float(scale), EPSILON), 0.0, 2.0)
    return result


def pulse_accents(
    band_onsets: dict[str, np.ndarray],
    frame_times: np.ndarray,
    beat_times: np.ndarray,
    beat_durations: np.ndarray,
) -> dict[str, np.ndarray]:
    """Pulse-synchronous accent value per band (max onset near each pulse)."""
    accents: dict[str, np.ndarray] = {}
    starts = np.searchsorted(frame_times, beat_times - 0.25 * beat_durations)
    ends = np.searchsorted(frame_times, beat_times + 0.35 * beat_durations)
    for name, onset in band_onsets.items():
        values = np.zeros(len(beat_times))
        for index in range(len(beat_times)):
            low = int(np.clip(starts[index], 0, len(onset) - 1))
            high = int(np.clip(ends[index], low + 1, len(onset)))
            values[index] = float(np.max(onset[low:high]))
        accents[name] = values
    return accents


def tactus_hypotheses(onset: np.ndarray, frame_rate: float, pulse_bpm: float) -> list[dict[str, float]]:
    """Confidence for the pulse, half-tempo and double-tempo interpretations."""
    centred = onset - np.mean(onset)
    autocorrelation = np.correlate(centred, centred, mode="full")[len(centred) - 1 :]
    reference = max(float(autocorrelation[0]), EPSILON)
    hypotheses: list[dict[str, float]] = []
    for ratio in (1.0, 0.5, 2.0):
        bpm = pulse_bpm * ratio
        if not 30.0 <= bpm <= 300.0:
            continue
        lag = int(round(frame_rate * 60.0 / bpm))
        if lag < 1 or lag >= len(autocorrelation):
            continue
        window = autocorrelation[max(1, lag - 1) : min(len(autocorrelation), lag + 2)]
        confidence = float(np.clip(np.max(window) / reference, 0.0, 1.0))
        hypotheses.append({"bpm": float(bpm), "ratio_to_pulse": float(ratio), "confidence": confidence})
    hypotheses.sort(key=lambda item: -item["confidence"])
    return hypotheses


def _fold_scores(
    accents: np.ndarray,
    window_start: int,
    window_length: int,
    template: MeterTemplate,
) -> tuple[float, int, float]:
    """Best (match, global phase, repeatability) for one accent stream/window.

    Phase is defined globally: position 0 of the cycle falls on pulses where
    ``(pulse_index - phase) % cycle == 0``.
    """
    cycle = template.cycle
    segment = accents[window_start : window_start + window_length]
    cycles = len(segment) // cycle
    if cycles < 2:
        return 0.0, 0, 0.0
    trimmed = segment[: cycles * cycle].reshape(cycles, cycle)
    mean_fold = trimmed.mean(axis=0)
    if float(np.std(mean_fold)) < 1e-9:
        return 0.0, 0, 0.0
    weights = template.weights()
    weights_z = (weights - weights.mean()) / max(float(np.std(weights)), EPSILON)
    fold_z = (mean_fold - mean_fold.mean()) / max(float(np.std(mean_fold)), EPSILON)
    best_match, best_rotation = -1.0, 0
    for rotation in range(cycle):
        match = float(np.mean(np.roll(fold_z, -rotation) * weights_z))
        if match > best_match:
            best_match, best_rotation = match, rotation
    row_std = trimmed.std(axis=1)
    valid = row_std > 1e-9
    if np.count_nonzero(valid) >= 2:
        rows_z = (trimmed[valid] - trimmed[valid].mean(axis=1, keepdims=True)) / row_std[valid][:, None]
        repeat = float(np.clip(np.mean(rows_z @ fold_z) / cycle, 0.0, 1.0))
    else:
        repeat = 0.0
    phase = int((window_start + best_rotation) % cycle)
    return float(np.clip(best_match, 0.0, 1.0)), phase, repeat


@dataclass(slots=True)
class WindowScores:
    """Scores for every template over every analysis window."""

    starts: np.ndarray  # pulse index of each window start
    scores: np.ndarray  # (n_windows, n_templates) combined score in [0, 1]
    phases: np.ndarray  # (n_windows, n_templates) best global phase
    band_scores: dict[str, np.ndarray]  # band -> (n_windows, n_templates)
    templates: list[MeterTemplate] = field(default_factory=list)


def score_windows(
    band_accents: dict[str, np.ndarray],
    templates: list[MeterTemplate],
    config: LocalMeterConfig,
) -> WindowScores:
    names = list(band_accents)
    n_pulses = len(next(iter(band_accents.values())))
    hop = max(1, config.window_hop_pulses)
    short = min(config.short_window_pulses, n_pulses)
    long = min(config.long_window_pulses, n_pulses)
    starts = np.arange(0, max(1, n_pulses - short + 1), hop, dtype=int)
    n_windows, n_templates = len(starts), len(templates)
    combined = np.zeros((n_windows, n_templates))
    phases = np.zeros((n_windows, n_templates), dtype=int)
    band_scores = {name: np.zeros((n_windows, n_templates)) for name in names}
    for w, start in enumerate(starts):
        long_start = max(0, min(start, n_pulses - long))
        variances = np.array([float(np.var(band_accents[name][start : start + short])) for name in names])
        weight_sum = float(np.sum(variances))
        band_weights = variances / weight_sum if weight_sum > EPSILON else np.full(len(names), 1.0 / len(names))
        for t, template in enumerate(templates):
            penalty = (
                config.complexity_penalty * (len(template.groups) - 1)
                + config.cycle_length_penalty * template.cycle
            )
            total, phase_votes = 0.0, {}
            for b, name in enumerate(names):
                match_s, phase_s, repeat_s = _fold_scores(band_accents[name], start, short, template)
                match_l, phase_l, repeat_l = _fold_scores(band_accents[name], long_start, long, template)
                score_s = match_s * (0.6 + 0.4 * repeat_s)
                score_l = match_l * (0.6 + 0.4 * repeat_l)
                band_value = 0.5 * score_s + 0.5 * score_l
                band_scores[name][w, t] = band_value
                total += band_weights[b] * band_value
                phase_votes[phase_s] = phase_votes.get(phase_s, 0.0) + band_weights[b] * score_s
                phase_votes[phase_l] = phase_votes.get(phase_l, 0.0) + band_weights[b] * score_l
            combined[w, t] = float(np.clip(total - penalty, 0.0, 1.0))
            phases[w, t] = max(phase_votes, key=phase_votes.get) if phase_votes else 0
    return WindowScores(starts=starts, scores=combined, phases=phases, band_scores=band_scores, templates=templates)


def window_novelty(scores: np.ndarray) -> np.ndarray:
    """Rhythmic novelty per window: posterior movement + dominant change."""
    n_windows = scores.shape[0]
    novelty = np.zeros(n_windows)
    if n_windows < 2:
        return novelty
    row_sums = np.maximum(scores.sum(axis=1, keepdims=True), EPSILON)
    posterior = scores / row_sums
    for w in range(1, n_windows):
        movement = 0.5 * float(np.sum(np.abs(posterior[w] - posterior[w - 1])))
        dominant_changed = float(int(np.argmax(scores[w])) != int(np.argmax(scores[w - 1])))
        novelty[w] = 0.6 * movement + 0.4 * dominant_changed
    peak = float(np.max(novelty))
    return novelty / peak if peak > EPSILON else novelty


AMBIGUOUS_STATE = -1


def decode_states(window_scores: WindowScores, novelty: np.ndarray, config: LocalMeterConfig) -> np.ndarray:
    """Viterbi decode over template states plus an explicit ambiguous state.

    Emissions are the window scores; the ambiguous state emits the window's
    best score minus the ambiguity threshold, so it wins whenever no single
    hypothesis maintains a clear sustained margin. Transition penalties are
    reduced near rhythmic novelty peaks.
    """
    scores = window_scores.scores
    n_windows, n_templates = scores.shape
    if n_windows == 0:
        return np.zeros(0, dtype=int)
    emissions = np.concatenate(
        (scores, (scores.max(axis=1) - config.ambiguity_threshold)[:, None]),
        axis=1,
    )
    n_states = n_templates + 1
    cost = emissions[0].copy()
    back = np.zeros((n_windows, n_states), dtype=int)
    for w in range(1, n_windows):
        penalty = config.transition_penalty * (1.0 - float(novelty[w]))
        stay = cost
        switch = float(np.max(cost)) - penalty
        switch_from = int(np.argmax(cost))
        new_cost = np.where(stay >= switch, stay, switch)
        back[w] = np.where(stay >= switch, np.arange(n_states), switch_from)
        cost = new_cost + emissions[w]
    states = np.zeros(n_windows, dtype=int)
    states[-1] = int(np.argmax(cost))
    for w in range(n_windows - 1, 0, -1):
        states[w - 1] = back[w, states[w]]
    return np.where(states == n_templates, AMBIGUOUS_STATE, states)


def _hypothesis_dict(template: MeterTemplate, phase: int, confidence: float) -> dict[str, Any]:
    return {
        "label": template.label,
        "cycle_pulses": template.cycle,
        "groups": list(template.groups),
        "phase": int(phase),
        "confidence": float(np.clip(confidence, 0.0, 1.0)),
    }


def _mode_phase(phases: np.ndarray) -> int:
    values, counts = np.unique(phases, return_counts=True)
    return int(values[int(np.argmax(counts))])


def _is_related_cycle(a: int, b: int) -> bool:
    return a % b == 0 or b % a == 0


def _run_regions(states: np.ndarray) -> list[tuple[int, int, int]]:
    """(state, first_window, last_window_inclusive) for contiguous runs."""
    runs: list[tuple[int, int, int]] = []
    start = 0
    for w in range(1, len(states) + 1):
        if w == len(states) or states[w] != states[start]:
            runs.append((int(states[start]), start, w - 1))
            start = w
    return runs


def build_regions(
    window_scores: WindowScores,
    states: np.ndarray,
    novelty: np.ndarray,
    beat_times: np.ndarray,
    beat_durations: np.ndarray,
    duration: float,
    config: LocalMeterConfig,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Turn decoded window states into classified, uncertainty-aware regions."""
    warnings: list[str] = []
    templates = window_scores.templates
    scores, phases, starts = window_scores.scores, window_scores.phases, window_scores.starts
    n_pulses = len(beat_times)
    runs = _run_regions(states)

    def pulse_time(index: int) -> float:
        if index >= n_pulses:
            return float(min(duration, beat_times[-1] + beat_durations[-1]))
        return float(beat_times[index])

    def run_pulse_span(first_w: int, last_w: int, is_last: bool) -> tuple[int, int]:
        p0 = int(starts[first_w])
        p1 = n_pulses if is_last else int(starts[last_w + 1])
        return p0, p1

    def top_hypotheses(first_w: int, last_w: int) -> list[dict[str, Any]]:
        mean_scores = scores[first_w : last_w + 1].mean(axis=0)
        order = np.argsort(-mean_scores)[: config.top_k]
        return [
            _hypothesis_dict(templates[t], _mode_phase(phases[first_w : last_w + 1, t]), mean_scores[t])
            for t in order
        ]

    def band_support(first_w: int, last_w: int, template_index: int) -> dict[str, float]:
        return {
            name: float(values[first_w : last_w + 1, template_index].mean())
            for name, values in window_scores.band_scores.items()
        }

    regions: list[dict[str, Any]] = []
    for run_index, (state, first_w, last_w) in enumerate(runs):
        is_last = run_index == len(runs) - 1
        p0, p1 = run_pulse_span(first_w, last_w, is_last)
        start_time = pulse_time(p0) if run_index else 0.0
        end_time = duration if is_last else pulse_time(p1)
        hypotheses = top_hypotheses(first_w, last_w)
        run_scores = scores[first_w : last_w + 1]
        region: dict[str, Any] = {
            "start": start_time,
            "duration": max(end_time - start_time, EPSILON),
            "start_pulse": p0,
            "end_pulse": p1,
            "hypotheses": hypotheses,
        }
        if p1 - p0 < config.min_region_pulses and len(runs) > 1:
            warnings.append("rhythm_region_too_short")
        if state == AMBIGUOUS_STATE:
            region["classification"] = "ambiguous"
            region["confidence"] = float(np.clip(1.0 - run_scores.max(axis=1).mean(), 0.0, 1.0)) * 0.5
            region["dominant_hypothesis"] = None
            regions.append(region)
            continue
        mean_scores = run_scores.mean(axis=0)
        dominant = float(mean_scores[state])
        others = np.delete(mean_scores, state)
        # Related cycles (half/double bars) corroborate the same metre; only
        # metrically unrelated hypotheses compete for the ambiguity margin.
        unrelated = [
            t
            for t in range(len(templates))
            if t != state and not _is_related_cycle(templates[state].cycle, templates[t].cycle)
        ]
        margin = dominant - (float(np.max(mean_scores[unrelated])) if unrelated else 0.0)
        dominant_hypothesis = _hypothesis_dict(
            templates[state], _mode_phase(phases[first_w : last_w + 1, state]), dominant
        )
        region["dominant_hypothesis"] = dominant_hypothesis
        region["margin"] = float(margin)
        region["supporting_layers"] = band_support(first_w, last_w, state)
        competitor = None
        if others.size:
            competitor_index = int(np.argsort(-mean_scores)[1] if int(np.argmax(mean_scores)) == state else np.argmax(mean_scores))
            competitor = competitor_index
        polymetric = False
        if competitor is not None:
            competitor_score = float(mean_scores[competitor])
            incompatible = not _is_related_cycle(templates[state].cycle, templates[competitor].cycle)
            if incompatible and dominant > EPSILON and competitor_score >= config.polymetric_support_threshold * dominant:
                state_bands = band_support(first_w, last_w, state)
                competitor_bands = band_support(first_w, last_w, competitor)
                if max(state_bands, key=state_bands.get) != max(competitor_bands, key=competitor_bands.get):
                    polymetric = True
                    region["classification"] = "polymetric"
                    region["confidence"] = float(np.clip(min(dominant, competitor_score), 0.0, 1.0))
                    region["secondary_hypothesis"] = _hypothesis_dict(
                        templates[competitor],
                        _mode_phase(phases[first_w : last_w + 1, competitor]),
                        competitor_score,
                    )
                    region["supporting_layers"] = {
                        dominant_hypothesis["label"]: state_bands,
                        region["secondary_hypothesis"]["label"]: competitor_bands,
                    }
        if not polymetric:
            if margin < config.ambiguity_threshold:
                region["classification"] = "ambiguous"
                region["confidence"] = float(np.clip(dominant * 0.5, 0.0, 1.0))
            else:
                region["classification"] = "metered"
                region["confidence"] = float(np.clip(dominant * (0.5 + 0.5 * np.tanh(margin / max(config.ambiguity_threshold, EPSILON))), 0.0, 1.0))
        regions.append(region)

    regions = _insert_crossovers(regions, window_scores, states, runs, beat_times, config, pulse_time)
    for index, region in enumerate(regions):
        region["index"] = index
    return regions, sorted(set(warnings))


def _insert_crossovers(
    regions: list[dict[str, Any]],
    window_scores: WindowScores,
    states: np.ndarray,
    runs: list[tuple[int, int, int]],
    beat_times: np.ndarray,
    config: LocalMeterConfig,
    pulse_time,
) -> list[dict[str, Any]]:
    """Identify metric crossovers between adjacent non-ambiguous runs.

    A crossover requires sustained material support for both hypotheses around
    the boundary with score trajectories moving in opposite directions. The
    boundary is represented as uncertain over the span where the two scores
    remain within ``crossover_margin`` of each other.
    """
    scores, starts, templates = window_scores.scores, window_scores.starts, window_scores.templates
    result: list[dict[str, Any]] = []
    for index, region in enumerate(regions):
        result.append(region)
        if index + 1 >= len(regions):
            continue
        state_a, _, last_a = runs[index]
        state_b, first_b, _ = runs[index + 1]
        if state_a == AMBIGUOUS_STATE or state_b == AMBIGUOUS_STATE or state_a == state_b:
            continue
        span = max(2, config.min_region_pulses // max(1, config.window_hop_pulses))
        left = max(0, last_a - span + 1)
        right = min(scores.shape[0], first_b + span)
        series_a = scores[left:right, state_a]
        series_b = scores[left:right, state_b]
        if len(series_a) < 4:
            continue
        half = len(series_a) // 2
        a_falling = float(series_a[:half].mean()) > float(series_a[half:].mean())
        b_rising = float(series_b[:half].mean()) < float(series_b[half:].mean())
        floor = 0.5 * min(float(scores[left:right].max(axis=1).mean()), 1.0)
        both_supported = float(series_a.mean()) >= floor * 0.5 and float(series_b.mean()) >= floor * 0.5
        if not (a_falling and b_rising and both_supported):
            continue
        close = np.flatnonzero(np.abs(series_a - series_b) <= config.crossover_margin)
        if close.size == 0:
            continue
        w0, w1 = left + int(close[0]), left + int(close[-1])
        p0 = int(starts[w0])
        p1 = int(starts[w1 + 1]) if w1 + 1 < len(starts) else len(beat_times)
        start_time, end_time = pulse_time(p0), pulse_time(p1)
        if end_time <= start_time:
            continue
        crossover = {
            "start": start_time,
            "duration": end_time - start_time,
            "start_pulse": p0,
            "end_pulse": p1,
            "classification": "metric_crossover",
            "confidence": float(np.clip(min(series_a.mean(), series_b.mean()), 0.0, 1.0)),
            "from_hypothesis": region.get("dominant_hypothesis"),
            "to_hypothesis": regions[index + 1].get("dominant_hypothesis"),
            "boundary_uncertainty_seconds": float((end_time - start_time) / 2.0),
            "dominant_hypothesis": None,
            "hypotheses": [
                hypothesis
                for source in (region.get("hypotheses", []), regions[index + 1].get("hypotheses", []))
                for hypothesis in source[:2]
            ],
        }
        result.append(crossover)
    return result


def beats_local_meter(
    regions: list[dict[str, Any]],
    window_scores: WindowScores,
    beat_times: np.ndarray,
    config: LocalMeterConfig,
) -> list[dict[str, Any]]:
    """Per-pulse local metric context (region, local metre, top hypotheses)."""
    templates = window_scores.templates
    starts, scores, phases = window_scores.starts, window_scores.scores, window_scores.phases
    assignments: list[dict[str, Any]] = []
    sorted_regions = sorted(
        (region for region in regions if region["classification"] != "metric_crossover"),
        key=lambda item: item["start_pulse"],
    )
    crossovers = [region for region in regions if region["classification"] == "metric_crossover"]
    for pulse in range(len(beat_times)):
        region = sorted_regions[-1] if sorted_regions else None
        for candidate in sorted_regions:
            if candidate["start_pulse"] <= pulse < candidate["end_pulse"]:
                region = candidate
                break
        for candidate in crossovers:
            if candidate["start_pulse"] <= pulse < candidate["end_pulse"]:
                region = candidate
                break
        window = int(np.clip(np.searchsorted(starts, pulse, side="right") - 1, 0, len(starts) - 1))
        order = np.argsort(-scores[window])[: config.top_k]
        window_hypotheses = [
            _hypothesis_dict(templates[t], int(phases[window, t]), float(scores[window, t])) for t in order
        ]
        local: dict[str, Any] | None = None
        if region is not None and region.get("dominant_hypothesis"):
            dominant = region["dominant_hypothesis"]
            cycle = int(dominant["cycle_pulses"])
            phase = int(dominant["phase"])
            local = {
                "cycle_pulses": cycle,
                "groups": list(dominant["groups"]),
                "phase": phase,
                "position_in_cycle": int((pulse - phase) % cycle),
                "confidence": float(dominant["confidence"]),
            }
        assignments.append(
            {
                "rhythm_region": int(region["index"]) if region is not None else None,
                "local_meter": local,
                "metric_hypotheses": window_hypotheses,
            }
        )
    return assignments


def region_bars(
    regions: list[dict[str, Any]],
    beat_times: np.ndarray,
    beat_durations: np.ndarray,
    duration: float,
) -> list[dict[str, Any]]:
    """Conservative bar generation.

    Only ``metered`` regions produce bars; ambiguous, polymetric, and crossover
    regions never fabricate confident bars. Partial cycles at region edges are
    omitted (documented rule): a bar is emitted only when all of its pulses lie
    inside the region.
    """
    bars: list[dict[str, Any]] = []
    for region in regions:
        if region["classification"] != "metered" or not region.get("dominant_hypothesis"):
            continue
        dominant = region["dominant_hypothesis"]
        cycle = int(dominant["cycle_pulses"])
        phase = int(dominant["phase"])
        p0, p1 = int(region["start_pulse"]), int(region["end_pulse"])
        first = p0 + (phase - p0) % cycle
        for bar_start in range(first, p1 - cycle + 1, cycle):
            start = float(beat_times[bar_start])
            end_index = bar_start + cycle
            end = (
                float(beat_times[end_index])
                if end_index < len(beat_times)
                else min(duration, float(beat_times[-1] + beat_durations[-1]))
            )
            if end <= start:
                continue
            bars.append(
                {
                    "index": len(bars),
                    "start": start,
                    "duration": end - start,
                    "confidence": float(region["confidence"]),
                    "rhythm_region": int(region["index"]),
                    "start_pulse": int(bar_start),
                    "cycle_pulses": cycle,
                    "groups": list(dominant["groups"]),
                }
            )
    return bars


def beat_rhythm_novelty(
    novelty: np.ndarray, starts: np.ndarray, n_pulses: int
) -> np.ndarray:
    """Map window novelty onto pulses for structural boundary blending."""
    values = np.zeros(n_pulses)
    if len(novelty) == 0:
        return values
    for pulse in range(n_pulses):
        window = int(np.clip(np.searchsorted(starts, pulse, side="right") - 1, 0, len(starts) - 1))
        values[pulse] = float(novelty[window])
    return values


def meter_summary(regions: list[dict[str, Any]], duration: float) -> str:
    weights: dict[str, float] = {}
    for region in regions:
        weights[region["classification"]] = weights.get(region["classification"], 0.0) + float(region["duration"])
    metered = weights.get("metered", 0.0)
    if weights.get("polymetric", 0.0) > 0.15 * duration:
        return "variable_polymetric"
    if len([r for r in regions if r["classification"] == "metered"]) > 1 or weights.get("metric_crossover", 0.0) > 0.0:
        if metered >= 0.5 * duration:
            return "variable"
    if metered >= 0.8 * duration and len({r["dominant_hypothesis"]["label"] for r in regions if r["classification"] == "metered"}) == 1:
        return "stable"
    if metered >= 0.5 * duration:
        return "variable"
    return "ambiguous"


def meter_warnings(
    regions: list[dict[str, Any]],
    tactus: list[dict[str, float]],
    duration: float,
    config: LocalMeterConfig,
) -> list[str]:
    """Auditable warnings; emitted only when their thresholds actually trip."""
    warnings: list[str] = []
    metered_labels = {
        region["dominant_hypothesis"]["label"]
        for region in regions
        if region["classification"] == "metered" and region.get("dominant_hypothesis")
    }
    if len(metered_labels) > 1:
        warnings.append("variable_meter_detected")
    if any(region["classification"] == "polymetric" for region in regions):
        warnings.append("polymetric_regions_detected")
    if any(region["classification"] == "metric_crossover" for region in regions):
        warnings.append("metric_crossover_detected")
    low_confidence_time = sum(
        float(region["duration"])
        for region in regions
        if region["classification"] != "metric_crossover" and float(region["confidence"]) < 0.3
    )
    if low_confidence_time > 0.5 * duration:
        warnings.append("local_meter_low_confidence")
    if len(tactus) >= 2 and tactus[0]["confidence"] > EPSILON and tactus[1]["confidence"] >= 0.8 * tactus[0]["confidence"]:
        warnings.append("tactus_ambiguity")
    unbarred = sum(
        float(region["duration"]) for region in regions if region["classification"] not in ("metered", "metric_crossover")
    )
    if unbarred > 0.5 * duration:
        warnings.append("bar_projection_unreliable")
    disagreement = 0
    checked = 0
    for region in regions:
        layers = region.get("supporting_layers")
        if region["classification"] == "polymetric":
            disagreement += 1
            checked += 1
        elif isinstance(layers, dict) and layers and all(isinstance(v, (int, float)) for v in layers.values()):
            checked += 1
            values = sorted((float(v) for v in layers.values()), reverse=True)
            if len(values) >= 2 and values[0] > EPSILON and values[1] < 0.35 * values[0]:
                disagreement += 0  # single-layer support is not a disagreement
    if checked and disagreement / checked >= 0.5:
        warnings.append("interband_metric_disagreement")
    return warnings


@dataclass(slots=True)
class LocalMeterResult:
    pulse_bpm: float
    tactus: list[dict[str, float]]
    regions: list[dict[str, Any]]
    beat_assignments: list[dict[str, Any]]
    bars: list[dict[str, Any]]
    windows: list[dict[str, Any]]
    beat_novelty: np.ndarray
    summary: str
    warnings: list[str]
    config: LocalMeterConfig


def analyze_local_meter(
    frames: FrameFeatures,
    sample_rate: int,
    beat_times: np.ndarray,
    beat_durations: np.ndarray,
    pulse_bpm: float,
    duration: float,
    config: LocalMeterConfig | None = None,
) -> LocalMeterResult:
    """Complete local metre analysis over an existing pulse grid."""
    config = config or LocalMeterConfig()
    frame_rate = sample_rate / frames.hop_length
    tactus = tactus_hypotheses(frames.onset_strength, frame_rate, pulse_bpm)
    templates = parse_templates(config)
    band_onsets = multiband_onsets(frames, config)
    band_accents = pulse_accents(band_onsets, frames.times, beat_times, beat_durations)
    window_scores = score_windows(band_accents, templates, config)
    novelty = window_novelty(window_scores.scores)
    states = decode_states(window_scores, novelty, config)
    regions, region_warnings = build_regions(
        window_scores, states, novelty, beat_times, beat_durations, duration, config
    )
    assignments = beats_local_meter(regions, window_scores, beat_times, config)
    bars = region_bars(regions, beat_times, beat_durations, duration)
    beat_novelty = beat_rhythm_novelty(novelty, window_scores.starts, len(beat_times))
    summary = meter_summary(regions, duration)
    warnings = sorted(set([*region_warnings, *meter_warnings(regions, tactus, duration, config)]))
    windows = [
        {
            "start_pulse": int(start),
            "start": float(beat_times[int(start)]),
            "novelty": float(novelty[w]),
            "hypotheses": [
                {
                    "label": templates[t].label,
                    "score": float(window_scores.scores[w, t]),
                    "phase": int(window_scores.phases[w, t]),
                }
                for t in np.argsort(-window_scores.scores[w])[: config.top_k]
            ],
            "band_support": {
                name: float(values[w, int(np.argmax(window_scores.scores[w]))])
                for name, values in window_scores.band_scores.items()
            },
        }
        for w, start in enumerate(window_scores.starts)
    ]
    return LocalMeterResult(
        pulse_bpm=float(pulse_bpm),
        tactus=tactus,
        regions=regions,
        beat_assignments=assignments,
        bars=bars,
        windows=windows,
        beat_novelty=beat_novelty,
        summary=summary,
        warnings=warnings,
        config=config,
    )
