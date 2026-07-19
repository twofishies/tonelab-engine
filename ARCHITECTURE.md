# Architecture and implementation plan

## Executive summary

ToneLab optimises for usable jump points rather than feature completeness. A
single offline analysis pass decodes locally, converts a copy to mono at
22.05 kHz, tracks beats from spectral flux, estimates 3/4 versus 4/4 and bar
phase, detects onset-bounded segments, and extracts chroma, MFCC-like timbre,
loudness, duration, and spectral features. Graph building is a separate,
repeatable step. It robustly normalises descriptors within the track, applies
explicit musical constraints, and tunes the distance threshold against desired
branch density. Rendering traverses the graph with a seeded policy and creates
an edit decision list plus a WAV.

The pipeline is:

1. local decode -> analysis mono/resample;
2. STFT/onset envelope -> tempo, beats, bars, optional tatums;
3. onset novelty -> hybrid onset/beat-aware segments;
4. frame features -> segment and beat aggregation -> temporal context;
5. robust normalisation -> pairwise distances -> jump graph;
6. seeded traversal -> edit decision list -> equal-power overlap render;
7. diagnostics and warnings.

## Audio ingest

`soundfile` decodes to floating point. Stereo is averaged only for analysis;
rendering reloads all original channels. Analysis resamples to 22,050 Hz with a
polyphase anti-aliasing filter. Samples are not loudness-normalised: within-song
loudness contrast is useful to the metric. Only non-finite values are removed.
Track peak and RMS are recorded. This policy avoids turning quiet intros into
false matches for loud choruses.

## Rhythmic analysis

The default onset envelope is half-wave-rectified spectral flux on log magnitudes,
locally mean-centred and smoothed. Tempo is the strongest autocorrelation lag
between 40 and 240 BPM, with a mild prior around 120 BPM. Beat placement starts
at a high-scoring onset and walks in both directions, selecting the best local
onset close to the predicted period. Confidence combines onset strength and
period consistency.

Bar inference evaluates 3- and 4-beat hypotheses and every phase, preferring a
phase whose first beat has a repeatable onset accent. Ambiguous scores generate
an `unstable_bar_estimation` warning. This is intentionally a degrade-gracefully
heuristic: beat tracking remains useful even if meter labels are uncertain.
Tatums are simple half-beat subdivisions and are marked with lower confidence.
This single-metre path is now the fallback used when local metre analysis (next
section) is disabled or overridden; otherwise bars and beat positions come from
the region-aware projection.

Rhythm detection is now a pluggable contract. `builtin` provides the dependency-
light path above. Optional `madmom` uses `RNNDownBeatProcessor` followed by
`DBNDownBeatTrackingProcessor(beats_per_bar=[3,4])`, providing beat positions in
the bar directly. Optional `essentia` uses the multifeature
`RhythmExtractor2013` at 44.1 kHz; its beat times use the same ToneLab accent
heuristic for meter because Essentia documents its meter algorithm as
experimental. Missing optional packages are errors for an explicitly requested
backend and are never silently replaced by `builtin`.

Tempo, meter, and first-downbeat overrides are applied after detection. A tempo
override creates an exact constant-period grid, anchored at the requested first
downbeat when supplied. Meter and downbeat overrides relabel that grid or the
detected beats. Artifacts retain detected values/confidences, assigned beat/time,
and override offsets, making manual correction reproducible.

## Local metre analysis

`tonelab/meter.py` (`local-multiband-meter-v1`) replaces the single global
meter label with windowed local analysis over the detected pulse grid. It
reuses the shared STFT frames to compute per-band spectral-flux onset
envelopes (low/low-mid/mid/high/full), samples them into pulse-synchronous
accent values, and scores every window against explicit metre templates:
simple cycles (2, 3, 4, ...) and additive groupings such as `2+2+3`. Each
template score folds short and long windows at every rotation, weighting
match quality by cycle-to-cycle repeatability and by per-band accent variance,
minus small complexity and cycle-length penalties.

A Viterbi decode over template states plus an explicit ambiguous state turns
window scores into contiguous regions; transition penalties relax near
rhythmic-novelty peaks so genuine metre changes are cheap while noise-driven
flips remain expensive. Regions are classified `metered`, `ambiguous`,
`polymetric` (two unrelated cycles supported by different bands), or
`metric_crossover` (a bounded uncertainty span between neighbouring metres).
Related cycles (half/double bars) corroborate the same metre, so the ambiguity
margin is computed only against metrically unrelated competitors.

Each beat receives its region index and a nullable `local_meter` projection
(cycle, groups, position, phase, confidence). The legacy `beat_in_bar` and
`bar_index` fields are projected from that local cycle when defensible and are
`null` otherwise — ambiguity is stated, never fabricated. Bars are rebuilt per
region with `cycle_pulses`, `groups`, and `start_pulse`; window novelty also
feeds section detection as a weighted rhythmic-novelty term. Explicit
`--meter`/`--first-downbeat` overrides disable local metre analysis (recorded
in `analysis_config.local_meter.applied`) because a forced grid would silently
contradict it; `--no-local-meter` or the profile can disable it directly.

## Structural atomisation

Segments are onset-bounded, but strong beat boundaries are inserted when no
nearby onset exists. This hybrid avoids both extremely long legato segments and
the fiction that every beat is one acoustically homogeneous event. Every
segment maps to its containing beat; every beat lists overlapping segments.

MVP sections use novelty in beat self-similarity with minimum-length pruning.
They are coarse diagnostic regions, not semantic verse/chorus labels. A future
version should use recurrence filtering and multi-scale novelty.

## Features and beat descriptors

One shared STFT produces:

- 12-bin energy-normalised chroma from frequency-to-pitch-class mapping;
- 13 DCT coefficients over 32 log-spaced spectral bands (an inspectable
  MFCC-like timbre substitute);
- frame RMS in dB and segment start/max/max-time/end loudness;
- spectral centroid, bandwidth, 85% rolloff, and flatness;
- duration and bar position;
- a context descriptor: the mean of previous/current/next beat chroma and
  timbre, with edge replication.

Frame features are time-weighted by overlap with the requested interval. Empty
or very short windows use the nearest frame. Variable beat durations therefore
remain comparable without time stretching.

## Similarity formula

For same-meter candidates, the whole-beat distance is:

```
D(i,j) = 0.35 d_chroma
       + 0.25 d_timbre
       + 0.10 d_loudness
       + 0.10 d_duration
       + 0.15 d_context
       + 0.05 d_spectral
       + meter_penalty
```

New analyses also produce directional 80 ms entry/exit descriptors. The graph
uses:

```text
Dboundary(exit(i), entry(j)) = 0.40 d_boundary_loudness
                              + 0.30 d_boundary_spectral
                              + 0.20 d_boundary_transient
                              + 0.10 d_waveform_risk

Dtransition(i,j) = 0.80 Dwhole(i,j) + 0.20 Dboundary(exit(i), entry(j))
```

`d_waveform_risk` equally combines robust differences in DC offset, zero-crossing
rate, edge sample value, and edge slope. Every component is persisted. Legacy
analyses without `boundary-v1` use `Dboundary = Dwhole`, preserving the original
ranking rather than inventing missing data.

- `d_chroma` is cosine distance of L1-normalised pitch-class energy. It detects
  harmonic compatibility while ignoring absolute energy.
- `d_timbre` is RMS Euclidean distance after per-coefficient median/IQR
  standardisation, clipped and scaled to `[0,1]`. It discourages cuts between
  unlike instrumentation or phonemes.
- `d_loudness` is absolute robust-z difference of beat dB RMS, clipped/scaled.
- `d_duration` is `min(1, abs(log(duration_i/duration_j)) / log(1.5))`, which is
  symmetric and tempo-relative.
- `d_context` averages cosine chroma and robust timbre distance over
  previous/current/next summaries, reducing single-frame coincidences.
- `d_spectral` is robust RMS distance of centroid/bandwidth/rolloff/flatness.
- meter position mismatch is rejected by default. With the explicit relaxed
  option it adds `0.35`, making it possible but intentionally expensive.
- with Analysis 1.2 local metre projections, that hard rule is replaced by
  `rhythm-compatibility-v1`: a confidence-aware score in `[0, 1]` where equal
  cycle/position scores 1, related cycles aligned modulo the smaller cycle
  score 0.7, shared group starts score moderately, and confident unrelated
  off-positions approach 0. The score shrinks toward a neutral 0.5 as the
  smaller of the two local-metre confidences falls, so ambiguous beats are
  penalised gently instead of being hard-rejected; hard rejection requires
  both beats confident (>= 0.5) with a base score <= 0.1. The penalty becomes
  `meter_penalty * alignment_strength * (1 - compatibility)`, and jumps whose
  endpoints lie in different rhythm regions add a configurable
  `cross_region_penalty`. Legacy artifacts without projections keep the exact
  historical rule.

Median/IQR statistics are stored in `graph.json`; near-constant dimensions fall
back to scale 1.0. Initial weights reflect the end goal: harmony and timbre
dominate, dynamics and timing guard seams, and context stabilises rankings.
They should ultimately be tuned from blinded listening ratings.

Candidates must be at least eight beats apart. Sequential edges are always
stored separately and never compete as jumps. After scoring, targets within two
beats of a better target for the same source are suppressed. A per-source cap
prevents repetitive hubs.

With `threshold=auto`, candidate distances are swept in increasing order until
the requested average branches per beat is approached, then normal caps and
duplicate suppression are applied. The chosen threshold and achieved density
are recorded. An explicit threshold makes experiments exactly repeatable.

## Jump graph and traversal

All beats have a normal sequential edge except the final beat. Scored jump edges
can be bidirectional or reverse-only. Traversal normally advances one beat. At a
branch opportunity, probability starts at 0.12, rises by 0.07 for every skipped
opportunity, caps at 0.75, and resets after a jump. Jump weights combine score
with a mild preference for long temporal distance. Recently targeted beats are
excluded when alternatives exist. The final beat must jump if it has an edge;
otherwise traversal restarts at beat zero and records the fallback. A supplied
random seed makes the complete edit decision list deterministic.

Graph 1.2 treats similarity as replacement of an upcoming beat. It compares
`matched_source` with `target`, but attaches the playable edge to the immediately
preceding beat (wrapping the final beat before beat zero). Whole-beat and meter
terms use the matched beat; the directional boundary term uses the actual
preceding-beat exit and target entry. This preserves `beat-then-edge-v1` while
avoiding the perceptual duplicate caused by hearing both similar beats.

The renderer slices the original decoded signal using beat times. Sequential
edges remain sample-contiguous with no fade. Discontinuous jump/restart edges use
an adaptive equal-power overlap (4–30 ms), a bounded ±3 ms multichannel cut
search, and an optional ±3 dB target-entry gain ramp. All treatment is recorded
in plan 1.1. A global peak safety gain is applied only when needed and is also
recorded. Hard and fixed modes remain available for controlled comparisons.
Output storage is allocated once and each beat is placed directly; only the
small overlap window is blended. This keeps long-render assembly linear in
output duration rather than repeatedly copying the accumulated mix.

## JSON schema

Machine-readable draft-2020-12 schemas live in `schema/analysis.schema.json` and
`schema/graph.schema.json`. Timing objects contain `start`, `duration`, and
`confidence`. Segment objects expose Echo Nest-inspired `pitches`, `timbre`,
`loudness_start`, `loudness_max`, `loudness_max_time`, and `loudness_end`.

## Configuration profiles

Packaged TOML profiles are strict policy bundles covering analysis, similarity,
graph construction, traversal, rendering, and diagnostics. Resolution order is
CLI override, then partial custom TOML, then named packaged profile. Unknown
keys and invalid ranges/weight sums fail before audio work begins. Artifacts
store the resolved semantic values and profile schema version; local TOML paths
are display provenance only and do not participate in content identity.

The similarity layer receives an immutable configuration object. Whole-beat,
boundary-component, whole/boundary-mix, and meter-penalty weights therefore
share one auditable code path for production profiles and the whole-only paired
listening baseline.
Beats contain meter mapping, segment indices, descriptors, and (after graph
building) candidates in the separate graph document. The split prevents graph
tuning from rewriting the expensive analysis artifact.

## Chosen libraries

- NumPy: vectorised audio/features and serialisable numeric results.
- SciPy: STFT, resampling, peak finding, DCT, filters, and distances.
- soundfile/libsndfile: local decode/encode while preserving original channels.
- Matplotlib: non-interactive diagnostic images.
- Optional madmom: RNN/DBN joint beat and downbeat decoding where its older
  dependency stack is supportable.
- Optional Essentia: multifeature beat tracking; it is resampled locally to its
  documented 44.1 kHz requirement.
- argparse/dataclasses/JSON from the standard library: transparent CLI and
  models without a framework dependency.

The MVP deliberately avoids librosa, madmom, Essentia, scikit-learn, networkx,
and numba. The required primitives are small and explicit here; excluding these
large or platform-sensitive stacks makes Python 3.11+ installation easier and
the heuristics inspectable. They remain sensible optional backends later—most
notably madmom/Essentia downbeats and librosa's mature CQT/chroma.

## Phased plan

### Phase 1: offline analysis MVP (implemented)

Tasks: local ingest, resample, onset/tempo/beat/bar inference, segmentation,
frame and beat features, JSON/schema, click/waveform diagnostics. Libraries:
NumPy, SciPy, soundfile, Matplotlib. Outputs: analysis JSON and diagnostics.
Risks: half/double tempo and poor meter on rubato material. Validation: click
track listening, synthetic pulse tests, waveform markers, confidence warnings.

### Phase 2: similarity and graph generation (implemented)

Tasks: robust normalisation, explicit metric, candidate constraints, threshold
density tuning, graph statistics and matrices. Outputs: graph JSON and plots.
Risks: sparse graphs and false vocal matches. Validation: branch histograms,
candidate auditions, density sweep, focused metric tests.

### Phase 3: deterministic remix rendering (initial implementation)

Tasks: seeded traversal, probability ramp, EDL, source slicing, short overlap.
Outputs: WAV and jump-plan JSON. Risks: clicks, doubled/missing transients, dead
ends. Validation: duration/sample-count assertions and repeated listening with
the same plan under alternative crossfades.

### Phase 4: interactive playback and visualisation

Tasks: audio-first background analysis/graph job, browser graph/waveform view,
Web Audio lookahead scheduler, live branch controls, branch audition. Libraries:
Python loopback HTTP, TypeScript, Web Audio, Canvas/SVG. Outputs:
static local app consuming current JSON. Risks: decode timestamp differences and
scheduler underruns. Validation: offline/live plan comparison and latency logs.

### Phase 5: quality improvements and benchmarking

Tasks: pluggable downbeat trackers, CQT/HPCP, recurrence sections, vocal/activity
penalties, adaptive crossfades, section-aware candidates, ANN, rated-transition
dataset and learned metric. Outputs: benchmark reports and versioned profiles.
Risks: overfitting a small listening set and platform variability. Validation:
fixture corpus, annotated beats, ABX transition ratings, regression thresholds.

The initial benchmark harness now checkpoints and resumes every corpus stage,
records the Git/dependency/platform/config/source provenance, validates every
artifact and render plan, and emits both a canonical manifest and a compact
Markdown report. Automated graph gates are separate from human transition
ratings: a structurally valid graph cannot satisfy audible-quality acceptance.

## Validation, tests, and listening workflow

Automated tests cover synthetic 120 BPM tracking, feature shapes/finite values,
distance symmetry, temporal/meter constraints, density caps, seeded traversal,
JSON schema, synthetic WAV end-to-end runs, benchmark resumption/failure
checkpoints, and exact graph-gate boundaries. Practical evaluation should
include loop-heavy electronic music, repeated-chorus pop, lyric-heavy songs,
and rubato/weak-tempo edge cases.

For each track: listen to the click track first; inspect beat/bar warnings;
inspect similarity blocks and graph density; audition the best/worst five jump
cuts; render three seeded two-minute mixes; rate timing, harmony, timbre, vocal
word break, and overall seam on a five-point scale. Store the seed and edge IDs
with every rating so failures are reproducible.

Diagnostics flag low median beat confidence, sparse graphs, excessive short
jumps, unstable meter, and a coarse lyric-risk proxy (high mid-band modulation
with low percussive onset contrast). The vocal proxy is only a warning—not a
vocal detector.

Analysis 1.2 artifacts additionally produce a metre-posterior heatmap, metre
hypothesis trajectories with a classified region overlay and rhythmic-novelty
track, and per-band support plots. The beat click track renders a distinct
third click for beats whose bar projection is ambiguous, and the JSON report
summarises every rhythm region with its classification, confidence, and
dominant hypothesis.

## Risks and mitigation

- Half/double tempo: expose BPM/confidence; add tempo override and pluggable
  trackers next.
- Wrong bars: meter mismatch is a graph constraint but can be disabled; later
  use a learned downbeat model.
- Vocal cuts: context and timbre reduce but do not solve them; add local source
  separation or vocal embeddings later.
- Clicks/transient duplication: short overlap now; add phase/zero-crossing and
  adaptive transient-aware fades.
- Sparse songs: auto-density reports the achieved result; relaxed meter,
  threshold, section-aware fallbacks, and key-transposed chroma are future knobs.
- Long tracks: current all-pairs graph is quadratic; use FAISS/Annoy or
  scikit-learn nearest neighbours on normalised descriptors beyond ~5,000 beats.
- Decoder variance: record library/version and sample rate; allow a local ffmpeg
  preprocessing adapter.

## Next improvements

Highest-value next steps are completing the generated human ratings, adding a
paired whole-beat baseline to the listening schema, and promoting the accepted
settings into validated versioned TOML profiles. The optional madmom/Essentia
adapters, adaptive crossfades, browser visualiser, boundary descriptors, and
selected/best/median/worst audition workflow are implemented. Recurrence-based
section labels remain useful; ANN matters only for unusually long inputs.
Beat-synchronous learned embeddings and user-rated metric learning should wait
until enough deterministic listening data exists.
