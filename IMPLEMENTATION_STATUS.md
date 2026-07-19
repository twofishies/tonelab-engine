# Implementation status

## Completed workstream: reproducibility foundation

Completed on 2026-07-16:

- canonical semantic artifact IDs using sorted compact JSON and SHA-256;
- explicit exclusions for creation time, artifact ID, and local display paths;
- SHA-256 fingerprints over canonical decoded float32 PCM plus sample metadata;
- analysis 1.1, graph 1.1, and plan 1.0 linkage;
- source-audio mismatch rejection with an explicit override;
- atomic JSON and WAV replacement;
- CLI overwrite protection through `--force`;
- JSON Schema plus semantic validation for timing, features, links, edges,
  fingerprints, sample placement, and exact render coverage;
- deterministic/tamper/mismatch tests;
- a validated real-MP3 analysis -> graph -> 15-second render round trip.

Real validation fixture `10 S.M.L.mp3` produced 205 beats at 123.05 BPM and a
1.2-branches-per-beat graph. It still reports `unstable_bar_estimation`, which is
useful confirmation that rhythm/downbeat quality remains a priority rather than
being hidden by the artifact work.

Still outstanding in baseline-hardening milestone M0:

- a validated TOML profile/configuration system;
- tempo, meter, and first-downbeat overrides;
- CI, linting, typing, migrations, and formal exit-code mapping;
- expanded decode fallback and signal-quality validation.

## Completed workstream: boundary-aware transitions and auditioning

Completed:

1. exit/entry boundary descriptors from fixed, versioned 80 ms windows;
2. component-level `Dboundary` and `Dtransition` scores while retaining the
   current whole-beat score;
3. `compare-beats` metric inspection;
4. selected-edge and non-overlapping best/median/worst audition manifests and
   context WAVs, plus a manifest-bound listening-ratings template;
5. directional-distance and end-to-end audition tests.

Real boundary-aware validation on `10 S.M.L.mp3` retained 246 branches at the
requested 1.2 branches/beat. Relative to the earlier whole-beat graph, median
jump span increased from 12 to 16 beats and short-jump fraction changed from
52.4% to 48.4%. Nine best/median/worst context clips were rendered successfully.
These graph changes are diagnostic only; they are not treated as an audible
quality win until the listening template is scored.

Still required before this slice is quality-qualified:

- score the generated paired whole-beat-versus-boundary listening sets on every
  sample;
- retain structured ratings and tune only from reproducible audition evidence;
- compare the already-implemented adaptive render treatment against the fixed
  10 ms baseline without changing traversal decisions.

## Completed workstream: stronger rhythm/downbeat backend

Completed:

- backend-neutral `RhythmResult` contract;
- built-in spectral-flux backend behind that contract;
- optional madmom RNN+DBN joint beat/downbeat adapter for 3/4 and 4/4;
- optional Essentia multifeature beat adapter with explicit 44.1 kHz resampling;
- exact tempo-grid, meter, and first-downbeat overrides with detected-versus-
  forced provenance;
- `compare-rhythm` availability and pairwise agreement diagnostics;
- adapter contract tests using deterministic fake madmom/Essentia processors;
- clean, actionable missing-dependency behaviour without silent fallback.

On `10 S.M.L.mp3`, the comparison artifact reports built-in tempo confidence
0.556 but meter confidence 0.027, quantitatively supporting the existing
`unstable_bar_estimation` warning. Optional native packages are not installed in
the current Python 3.14 Windows environment, so their real model outputs remain
to be benchmarked in compatible local environments.

## Completed workstream: frozen plan/render semantics

Completed:

- plan 1.1 `beat-then-edge-v1` semantics;
- abstract codec-independent and rendered sample-specific stages;
- `make-plan` CLI and canonical abstract plans;
- sample-contiguous sequential playback with no destructive fades;
- jump-only adaptive 4–30 ms equal-power fades;
- bounded ±3 ms multichannel cut search and ±3 dB entry-gain ramps;
- concrete half-open source/output sample ranges and transition records;
- recorded output peak safety gain and exact-duration output;
- schema/semantic validation and a committed seed-7 golden plan fixture;
- fixed and hard boundary modes for controlled listening comparisons.

Real `10 S.M.L.mp3` verification produced a valid 30-second abstract plan and
three valid 15-second rendered plans using the same seed. The adaptive plan had
four jumps, selected fades from 4.97–8.57 ms, adjusted all four cut pairs, used
four bounded entry-gain ramps, and recorded a -0.49 dB peak safety gain. Fixed
and hard comparison WAVs use the identical traversal decisions.

Listening templates still need human scores; algorithmic tests cannot substitute
for that acceptance evidence.

## Completed workstream: browser artifact visualiser and live player

Completed:

- packaged, dependency-free-at-runtime TypeScript visualiser served only from
  `127.0.0.1` via `tonelab serve`;
- a single audio-file interaction that automatically decodes in the browser and
  queues local Python analysis plus graph construction in the background;
- friendly queued/analysis/graph/ready progress states with no artifact inputs;
- bounded same-origin raw-audio jobs, temporary-upload removal, and an explicit
  512 MiB local upload ceiling;
- responsive waveform, rhythm grid, section shading, current/selected beat
  markers, jump arcs, and ranked boundary/whole candidate inspection;
- a precisely specified unsigned-32 `tonelab.xorshift32-v1` generator shared by
  Python and TypeScript, with both runtimes locked to the same golden fixture;
- Web Audio scheduling 750 ms ahead, sample-accurate beat segments, jump-only
  live overlap, seeded traversal, and live graph-policy controls;
- a demo track that exercises the real background analysis path;
- packaged-asset, background-job, and browser golden tests.

Offline adaptive rendering remains the audible-quality reference. The live
player deliberately uses a shorter fixed treatment and does not claim PCM
fingerprint equivalence between Web Audio decoding and libsndfile decoding.

## Completed workstream: benchmark and quality acceptance harness

Completed:

- a deterministic, resumable `tonelab benchmark` corpus runner with per-stage
  checkpoints and failure isolation;
- analysis/graph/schema validation, diagnostics, 15 stratified auditions,
  three seeded two-minute mixes, and a ten-minute reliability render per track;
- automated balanced-profile graph gates for density, source coverage, span,
  local-jump fraction, meter position, target suppression, and reverse edges;
- canonical environment/config/source provenance and aggregate JSON/Markdown
  reporting;
- linear-output renderer assembly, replacing repeated whole-mix copying that
  made long reliability renders grow quadratically.

The full bundled corpus completed on 2026-07-16: five MP3s, 2,257 detected
beats, 75 audition clips, 15 two-minute mixes, and five ten-minute reliability
renders. All five workflows completed without failure and all five graphs pass
the automated balanced-profile gates. Meter confidence remains weak on three
tracks (0.027, 0.179, and 0.057), so graph validity is not being presented as
proof of downbeat correctness. Listening acceptance is intentionally pending at
0/75 ratings.

## Current workstream: scored listening and configuration profiles

Implemented tooling:

- strict packaged TOML profiles for `balanced`, `conservative`, `exploratory`,
  and `reverse`;
- CLI-over-config-over-profile precedence for analysis, graph, traversal, and
  render policy, with unknown keys rejected;
- resolved profile provenance embedded in analysis, graph, and plan artifacts;
- configurable whole, boundary, and transition-mix weights rather than hidden
  similarity constants;
- deterministic blinded `paired-audition` clips comparing a boundary-ranked
  target with the best eligible whole-beat-only target for the same source;
- paired preference aggregation for the 70% tie-or-improve gate.

The refreshed five-track benchmark contains all 75 ordinary transition-rating
items and all 75 blinded paired preferences. It completed with five workflows
and five graph-gate passes; both human score sets remain 0/75 pending review.

Still human-blocked rather than implementation-blocked: complete the generated
five-point transition ratings and paired A/B preferences, then tune weights only
from retained evidence. No algorithmic score is allowed to stand in for this
listening gate.

## Added post-1.0 capability roadmap

The specification now carries explicit future contracts for scoped key/scale
detection, nondestructive note/scale transformation, composable song views, a
stable experiment/event API, and the classic Infinite Jukebox donut. “Wildcards”
is retained as a research item, provisionally covering selector predicates or
dynamic graph targets; its deterministic behavior and safety boundary must be
defined before implementation.

## Completed defect correction: branch before the matched beat

Graph 1.2 now distinguishes the played edge `source` from `matched_source`, the
upcoming beat whose descriptors match the target. Branches leave the preceding
beat, so the matched source beat is replaced rather than heard immediately
before its similar target. Whole/meter scoring uses `matched_source`; directional
boundary scoring uses the actual preceding-beat exit. The final beat wraps as
the predecessor of beat zero for scored infinite playback.

Meter alignment is profile/CLI configurable from 0 (ignored) to 1 (strict,
default), stored in graph parameters, and exposed as a browser slider that
rebuilds the graph from retained local analysis without re-uploading audio.

Fresh Graph 1.2 validation on all five bundled MP3s completed without failure
and retained five of five balanced graph-gate passes. A representative
`10 S.M.L.mp3` 30-second render produced a valid linked plan with ten jumps; its
recorded decisions confirm that each `matched_source` is skipped when its target
is selected.

## Completed workstream: local metre analysis (Analysis 1.2)

Completed:

- `local-multiband-meter-v1`: windowed multiband accent evidence over the
  detected pulse grid, scored against explicit simple and additive metre
  templates (for example `7 = 2+2+3`), with short/long-window folding,
  repeatability weighting, and small complexity/cycle-length penalties;
- Viterbi region decoding with an explicit ambiguous state and novelty-relaxed
  transitions, producing `metered`, `ambiguous`, `polymetric`, and
  `metric_crossover` regions with dominant/top-k hypotheses, margins, and
  per-band support; related metric levels (half/double cycles) corroborate
  rather than compete for the ambiguity margin;
- per-beat `rhythm_region` plus nullable `local_meter` projections; legacy
  `beat_in_bar`/`bar_index` follow the projection or become `null` — ambiguity
  is stated rather than fabricated;
- region-derived bars (`cycle_pulses`, `groups`, `start_pulse`) and a
  rhythmic-novelty contribution to section detection;
- Analysis schema 1.2.0 with full JSON-Schema and semantic validation of
  regions, hypotheses, projections, and cross-references; 1.0/1.1 artifacts
  remain readable and buildable;
- `rhythm-compatibility-v1` in the similarity layer: a confidence-aware score
  replacing the hard bar-position rule, shrinking toward neutral 0.5 under
  uncertainty, hard-rejecting only confidently incompatible positions, and
  recording per-edge compatibility components; legacy analyses keep the exact
  historical rule;
- a configurable `cross_region_penalty` for jumps spanning rhythm regions,
  recorded in graph parameters with the compatibility model version;
- profile keys (`analysis.local_meter`, `graph.cross_region_penalty`) across
  all four built-in profiles, CLI `--local-meter/--no-local-meter` and
  `--cross-region-penalty`, and automatic disablement under `--meter` or
  `--first-downbeat` overrides with `analysis_config.local_meter.applied`
  provenance;
- diagnostics: metre-posterior heatmap, hypothesis trajectories with region
  overlay and rhythmic novelty, per-band support plots, an ambiguous-beat
  click, and rhythm-region summaries in the JSON report; benchmark meter gates
  are now null-safe and prefer local projections;
- eighteen regression tests covering steady/changing/unmetered synthetic
  content, template parsing, every compatibility branch, distance integration,
  profile validation, and enabled/disabled/overridden `analyze` paths. The
  full suite passes (59 tests).

Not yet done: fresh five-track corpus benchmarking with local metre enabled,
and human listening validation of cross-region jump quality. Real-material
region classifications should be reviewed before trusting `meter_summary` on
weak-meter tracks.
