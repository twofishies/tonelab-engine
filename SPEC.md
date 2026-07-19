# ToneLab Engine completion specification

**Status:** Draft for implementation  
**Target release:** 1.0  
**Specification version:** 1.0.0  
**Last updated:** 2026-07-16

### Approved delivery sequence

The implementation order is locked as follows:

1. canonical artifacts, decoded-audio fingerprints, linkage, and validation;
2. boundary-aware transition distance plus best/median/worst audition tooling;
3. an optional stronger local downbeat backend behind the unchanged schema;
4. browser visualisation/playback only after plan semantics are frozen.

This ordering is deliberate: rhythm/downbeat correctness and actual cut-boundary
quality are expected to dominate perceived jump quality on real music. The
browser must not freeze or duplicate semantics that are still changing.

Implementation note: the rhythm backend contract now supports `builtin`,
optional madmom RNN+DBN downbeats, and optional Essentia multifeature beats, plus
tempo/meter/first-downbeat overrides and backend comparison reports. Native
madmom/Essentia quality still requires benchmarking in compatible environments.
Analysis 1.2 adds windowed local metre analysis with classified rhythm regions
and nullable per-beat bar projections (RHY-009 to RHY-012, section 7.2b);
real-corpus benchmarking with local metre enabled remains outstanding.

## 1. Purpose

This document is the normative delivery specification for completing ToneLab
Engine: a fully local replacement for the audio-analysis and playback-decision
parts of Echo Nest needed by an Infinite/Eternal Jukebox-style application.

The existing repository is the implementation baseline. It already contains an
offline analysis MVP, explicit beat-distance model, graph builder, seeded
offline renderer, JSON schemas, diagnostics, and tests. This specification
defines the work required to turn that baseline into a reliable, measurable,
cross-platform 1.0 product.

The terms **MUST**, **SHOULD**, and **MAY** are normative. Requirement IDs are
stable and should be referenced by issues, commits, tests, and release notes.

## 2. Product outcome

A user can give ToneLab a local audio file and, without a network connection:

1. produce inspectable beat-, bar-, section-, and segment-level analysis;
2. generate a tunable graph of musically plausible beat jumps;
3. inspect and audition analysis and transition quality;
4. render an exact-duration deterministic remix and its edit decision list;
5. play an effectively unbounded interactive remix in a local browser UI; and
6. reproduce every decision from versioned artifacts, configuration, and seed.

ToneLab is a local Echo Nest analogue. It MUST NOT claim binary or semantic
compatibility with Echo Nest and MUST NOT require Spotify identifiers, Spotify
APIs, paid services, cloud inference, or telemetry.

## 3. Scope

### 3.1 In scope for 1.0

- Local WAV, FLAC, OGG, and MP3 ingest on Windows, macOS, and Linux.
- Mono analysis with original-channel rendering.
- Beat, tempo, meter/downbeat, bar, tatum, onset-segment, and coarse-section
  analysis with confidence and warnings.
- Beat-synchronous chroma, timbre, dynamics, duration, spectral, boundary, and
  temporal-context descriptors.
- Explicit hand-tuned similarity profiles and auditable normalisation.
- Exact threshold mode and target-density graph mode.
- Seeded traversal, offline EDL/WAV rendering, and transition audition.
- Short adaptive crossfades with safe fallback.
- Static/local browser visualisation and scheduled Web Audio playback.
- JSON Schema-validated, versioned analysis, graph, plan, and benchmark output.
- Automated tests and a repeatable listening/benchmark workflow using all files
  in `samples/`.
- Optional higher-quality local rhythm backends when their dependencies are
  installed; the default installation MUST remain practical.

### 3.2 Explicitly out of scope for 1.0

- Spotify integration, streaming-service playback, account handling, or DRM.
- Cloud-hosted analysis, remote models, telemetry, or collaborative accounts.
- Perfect Echo Nest field reproduction.
- Automatic copyright acquisition or music-library management.
- Deep metric learning without a versioned local transition-rating dataset.
- DAW-quality time stretching, source separation, or stem remixing.
- Mobile-native applications.

### 3.3 Design priorities, in order

1. Stable musical boundaries.
2. Audible transition quality.
3. Reproducibility and inspectability.
4. Graceful degradation and useful diagnostics.
5. Cross-platform local operation.
6. Performance.
7. Feature breadth.

## 4. Baseline and required compatibility

The current commands are the compatibility baseline:

```text
tonelab analyze <input_audio> --out <analysis.json>
tonelab build-graph <analysis.json> --out <graph.json>
tonelab render-remix <input_audio> <analysis.json> <graph.json>
    --minutes <number> --seed <integer> --out <remix.wav>
tonelab diagnostics <input_audio> <analysis.json> <graph.json>
    --out-dir <directory>
tonelab validate <analysis.json> [graph.json]
```

These forms MUST remain valid through 1.x. New options may be added. Breaking
artifact changes require a schema-version change and a documented migration.

## 5. System architecture

```text
Local audio
   |
   v
Decoder -> source fingerprint -> mono/resample analysis signal
   |                                  |
   |                                  v
   |                     rhythm + segment + section analysis
   |                                  |
   |                                  v
   |                       frame and atom descriptors
   |                                  |
   |                         analysis.json + diagnostics
   |                                  |
   |                                  v
   |                       similarity + candidate rules
   |                                  |
   |                         graph.json + auditions
   |                                  |
   +--------------------------+-------+
                              v
                  seeded traversal / live policy
                         |             |
                         v             v
                    plan.json      browser scheduler
                         |
                         v
                 boundary-aware renderer
                         |
                         v
                     remix.wav
```

The implementation MUST retain these module boundaries:

- `audio`: decode, encode, channel policy, resample, fingerprint;
- `beats`: onset, tempo, beat, meter/downbeat, bars, tatums;
- `segments`: acoustic atom boundaries and beat mapping;
- `features`: shared frames, atom aggregation, boundary/context descriptors;
- `analyze`: orchestration only;
- `similarity`: normalisation and pure distance functions;
- `graph_builder`: candidate policy, density selection, graph statistics;
- `traversal`: deterministic decisions independent of audio rendering;
- `render_remix`: source slicing and boundary treatment;
- `diagnostics`: reports, plots, click tracks, and auditions;
- `schema`: models, migrations, validation, JSON I/O;
- `cli`: argument parsing and user-facing exit behaviour;
- `web`: visualisation and live playback, consuming public artifacts only.

Analysis, graph construction, traversal, and rendering MUST remain independently
callable Python APIs. The browser UI MUST consume the same persisted artifacts
as the CLI and MUST NOT depend on private Python in-memory state.

## 6. Functional requirements

### 6.1 Audio ingest

- **ING-001:** The system MUST decode WAV, FLAC, OGG, and MP3 locally.
- **ING-002:** The default decoder MUST be libsndfile through `soundfile`.
- **ING-003:** A local ffmpeg fallback SHOULD be supported when ffmpeg is
  available. The command, version, and resulting PCM format MUST be recorded.
- **ING-004:** Decode failures MUST name the file, attempted backend, and a
  concrete local remediation. They MUST NOT produce partial analysis JSON.
- **ING-005:** Analysis MUST use a mono copy. Rendering MUST preserve the source
  channel count unless the user explicitly requests a channel conversion.
- **ING-006:** The default analysis sample rate MUST be 22,050 Hz and MUST be
  configurable. Resampling MUST use an anti-aliasing polyphase or equivalent
  high-quality local method.
- **ING-007:** Analysis MUST NOT apply automatic loudness normalisation. Peak,
  RMS, clipping count, DC offset, and decode format MUST be recorded.
- **ING-008:** Every analysis MUST contain a source fingerprint. The minimum is
  SHA-256 over decoded PCM metadata plus sampled PCM blocks; a full-file SHA-256
  MAY also be offered.
- **ING-009:** Graph, plan, renderer, and UI operations MUST reject mismatched
  fingerprints unless an explicit `--allow-source-mismatch` override is given.

### 6.2 Rhythm and musical time

- **RHY-001:** Analysis MUST output tempo, tempo confidence, beats, beat
  confidence, inferred meter, meter confidence, bars, and beat position in bar.
- **RHY-002:** Every timing item MUST contain `start`, `duration`, and
  `confidence`. Times are seconds from decoded PCM frame zero.
- **RHY-003:** Beat starts MUST be strictly increasing and durations MUST be
  positive. The final beat MUST not extend beyond decoded duration by more than
  one source sample.
- **RHY-004:** The built-in tracker MUST remain dependency-light and MUST expose
  `--tempo`, `--meter`, and `--first-downbeat` overrides.
- **RHY-005:** Half/double-tempo alternatives SHOULD be scored and written to
  diagnostics when confidence is low.
- **RHY-006:** The backend interface MUST allow optional local implementations
  such as madmom or Essentia without changing the output schema.
- **RHY-007:** At least 3/4 and 4/4 MUST be considered. Unknown/unstable meter
  MUST be representable without preventing beat-based graph construction.
- **RHY-008:** Tatums MAY be inferred subdivisions; inferred rather than detected
  tatums MUST be labelled and have appropriately reduced confidence.
- **RHY-009:** Analysis 1.2 MUST support windowed local metre analysis over the
  detected pulse grid: multiband accent evidence, explicit simple and additive
  metre templates (for example `7 = 2+2+3`), per-window scored hypotheses, and
  a decoded region segmentation classifying each span as `metered`,
  `ambiguous`, `polymetric`, or `metric_crossover`.
- **RHY-010:** Each beat MUST carry its region index and either a full local
  metre projection (`cycle_pulses`, `groups`, `position_in_cycle`, `phase`,
  `confidence`) or an explicit `null` when the region is ambiguous. The legacy
  `beat_in_bar`/`bar_index` fields MUST agree with the projection when present
  and MUST be `null` rather than fabricated when it is not.
- **RHY-011:** Local metre analysis MUST be disabled automatically when the
  user forces `--meter` or `--first-downbeat`, and MUST be independently
  switchable via profile or `--local-meter/--no-local-meter`; the resolved
  state MUST be recorded in `analysis_config.local_meter.applied`.
- **RHY-012:** Related metric levels (half/double cycles) MUST corroborate
  rather than compete: ambiguity margins are computed only against metrically
  unrelated hypotheses.
- **RHY-013:** A click-track command MUST render distinct downbeat and beat
  clicks, optionally mixed with attenuated source audio. Beats with a `null`
  bar projection use a distinct third click.

### 6.3 Segments and sections

- **STR-001:** Segments MUST be local acoustic atoms bounded by detected onsets,
  with beat boundaries inserted where no close onset exists.
- **STR-002:** Segments MUST cover the decoded track without overlaps or gaps
  greater than one analysis hop, except where an explicitly documented leading
  silence policy applies.
- **STR-003:** Every segment MUST identify its containing or dominant beat.
  Every beat MUST list all overlapping segment indices.
- **STR-004:** Segment confidence MUST be local to the boundary/region; it MUST
  NOT reuse a track-global maximum.
- **STR-005:** Coarse sections MUST use recurrence/self-similarity plus novelty,
  enforce a configurable minimum length, and expose confidence. Labels such as
  verse/chorus MUST NOT be asserted unless produced by a separately documented
  classifier.
- **STR-006:** Silence and low-information regions SHOULD be detected and
  represented for jump suppression.

### 6.4 Descriptors

- **FEAT-001:** Segment objects MUST contain 12-bin `pitches`, a timbre vector,
  `loudness_start`, `loudness_max`, `loudness_max_time`, and `loudness_end`.
- **FEAT-002:** Beat descriptors MUST contain chroma, timbre, spectral
  descriptors, RMS/loudness, duration, and position in bar.
- **FEAT-003:** Beat descriptors MUST contain previous/current/next context or
  an equivalent explicitly versioned context window.
- **FEAT-004:** Version 1.0 MUST add boundary descriptors for the final 40-100 ms
  of a source beat and first 40-100 ms of a target beat. Boundary descriptors
  MUST include loudness, spectral shape, and transient strength.
- **FEAT-005:** Variable-duration atoms MUST aggregate frames by temporal overlap
  or a documented equivalent. Empty intervals MUST use a deterministic nearest
  frame fallback and generate a warning counter.
- **FEAT-006:** All vectors MUST have fixed, schema-declared dimensions and only
  finite numeric values.
- **FEAT-007:** Feature implementation and configuration versions MUST be stored
  so cached analyses can be invalidated safely.
- **FEAT-008:** Optional CQT/HPCP and vocal-activity features MAY extend the
  descriptor. They MUST be namespaced/versioned and MUST NOT silently change the
  default metric.

### 6.5 Similarity

- **SIM-001:** Similarity MUST be a pure function of two beat records, stored
  normalisation statistics, and a versioned profile.
- **SIM-002:** The default whole-beat distance MUST retain the baseline formula:

  ```text
  Dwhole(i,j) = 0.35 d_chroma
              + 0.25 d_timbre
              + 0.10 d_loudness
              + 0.10 d_duration
              + 0.15 d_context
              + 0.05 d_spectral
              + meter_penalty
  ```

- **SIM-003:** The 1.0 transition score MUST add a boundary term without hiding
  the whole-beat components:

  ```text
  Dtransition(i,j) = 0.80 Dwhole(i,j) + 0.20 Dboundary(exit(i), entry(j))
  ```

  `Dboundary` initially consists of 0.40 loudness discontinuity, 0.30 spectral
  discontinuity, 0.20 transient mismatch, and 0.10 DC/zero-crossing risk. Every
  component and final value MUST be written to graph edges.

- **SIM-004:** Chroma uses cosine distance. Timbre/spectral vectors use robust
  median/IQR standardisation and clipped RMS Euclidean distance. Loudness uses
  clipped robust-z difference. Duration uses symmetric absolute log ratio.
- **SIM-005:** Same position in bar MUST be a hard default constraint. A stored
  meter-alignment strength from 0 (ignore position) to 1 (strict same position)
  MUST allow explicit relaxation; intermediate values apply a stored penalty.
- **SIM-005b:** When local metre projections exist, the hard rule is replaced by
  a confidence-aware compatibility score in `[0, 1]`: identical cycle/position
  scores 1, related cycles aligned modulo the smaller cycle score high, group
  starts score moderately, and unrelated off-positions score near zero. The
  score MUST shrink toward a neutral 0.5 as the smaller local-metre confidence
  decreases; ambiguous beats are neutral, never hard-rejected. Hard rejection
  is permitted only when both beats are confident and the base score is very
  low. Beats without projections MUST fall back to the SIM-005 rule, and the
  compatibility model version MUST be recorded in graph parameters.
- **SIM-005c:** Jumps whose endpoints lie in different rhythm regions MUST add
  a stored, configurable `cross_region_penalty` to the whole-beat distance.
- **SIM-006:** Default candidates MUST be separated by at least eight beats.
  Sequential edges are never jump candidates.
- **SIM-007:** Target-neighbour suppression MUST retain only the best candidate
  within a configurable radius, avoiding runs of near-duplicate branches.
- **SIM-008:** All metric weights MUST be configurable by a named TOML profile.
  The resolved profile MUST be embedded in the graph artifact.
- **SIM-009:** A `tonelab compare-beats` command MUST print every component and
  normalised value for one pair of beat indices.

### 6.6 Graph construction

- **GRF-001:** A graph contains a sequential edge `i -> i+1` for every beat but
  the last and zero or more scored jump edges.
- **GRF-002:** A jump edge `i -> j` has one fixed meaning: after beat `i` has
  played, playback begins at the start of beat `j`. The renderer, EDL, UI, and
  plots MUST use this convention.
- **GRF-002A:** Similarity matches an upcoming `matched_source` beat against the
  target, but the playable edge source MUST be the immediately preceding beat.
  The target replaces—not follows—the matched beat. Edges MUST store both roles,
  and boundary scoring MUST compare the actual preceding-beat exit with the
  target entry. The track-final beat is the predecessor of beat zero.
- **GRF-003:** Graph building MUST support exact threshold, target average
  branch density, maximum branches per source, minimum separation, reverse-only,
  forward-only, and bidirectional policies.
- **GRF-004:** Auto-density mode MUST record requested density, achieved density,
  selected threshold, candidate count before/after every filter, and sources
  that could not receive a candidate.
- **GRF-005:** Auto-density MUST be deterministic for identical analysis,
  profile, and arguments.
- **GRF-006:** Graph output MUST contain per-beat candidate lists, flat edges,
  formula metadata, normalisation, parameters, statistics, and warnings.
- **GRF-007:** Statistics MUST include beat/branch counts, beats with branches,
  jump-only weak components, source out-degree distribution, temporal span
  distribution, forward/reverse counts, short-jump fraction, section-crossing
  fraction, and a documented loop estimate.
- **GRF-008:** Graph construction SHOULD use exact all-pairs search below a
  configurable size. Above 5,000 beats it SHOULD support an optional approximate
  nearest-neighbour backend and record recall diagnostics against a sampled exact
  search.
- **GRF-009:** Section-aware mode SHOULD prevent over-concentration in one
  section and SHOULD allow a long-section/chorus preference.
- **GRF-010:** Low-information/silence beats MUST be suppressed as jump sources
  or targets by default unless they match compatible silence.

### 6.7 Traversal

- **TRV-001:** Normal playback advances to the next beat.
- **TRV-002:** At branch opportunities, the default jump probability starts at
  0.12, rises by 0.07 after each skipped opportunity, caps at 0.75, and resets
  after a jump. Resolved values MUST be stored in the plan.
- **TRV-003:** Traversal MUST support a seed and MUST be bit-for-bit decision
  deterministic for the same artifacts, profile, duration, seed, and ToneLab
  minor version.
- **TRV-004:** Targets in a configurable recent-target window MUST be excluded
  when alternatives exist.
- **TRV-005:** Candidate weighting MUST incorporate edge score and MAY apply a
  documented long-branch or section-diversity preference.
- **TRV-006:** End-of-track behaviour MUST attempt an eligible graph branch,
  then a compatible scored restart edge, and only then beat zero. Every fallback
  MUST be recorded distinctly.
- **TRV-007:** Traversal MUST prevent a short pathological cycle from dominating
  output. The default heuristic MUST penalise repeated directed edges and cycles
  shorter than two bars within the recent history.
- **TRV-008:** The plan MUST remain independent of decoded sample rate and audio
  samples; it operates on beat IDs and source seconds.

### 6.8 Offline rendering and audition

- **REN-001:** Rendered output MUST have the requested duration to within one
  output sample, including when overlap is enabled.
- **REN-002:** Output MUST preserve source sample rate and channel count by
  default and support explicit sample-rate/channel options.
- **REN-003:** The default boundary treatment MUST use a 10 ms equal-power
  overlap and MUST avoid NaN, clipping above the selected limiter policy, and
  channel misalignment.
- **REN-004:** Adaptive mode SHOULD choose 4-30 ms based on transient strength,
  loudness discontinuity, and available beat duration.
- **REN-005:** A zero-crossing adjustment MAY move a cut by at most 3 ms. Any
  adjustment MUST be recorded in the EDL and MUST not change musical beat IDs.
- **REN-006:** Transition loudness matching MAY apply a bounded gain ramp of at
  most 3 dB. Applied gain MUST be recorded.
- **REN-007:** Plan JSON MUST contain source fingerprint, artifact IDs, seed,
  traversal configuration, every beat decision, intended and actual sample
  boundaries, fades/gain, fallback reasons, and exact rendered duration.
- **REN-008:** `tonelab audition <audio> <analysis> <graph> --edge i:j` MUST
  render configurable context before and after a selected transition.
- **REN-009:** `tonelab audition --best N` and `--worst N` MUST render a labelled
  audition set and manifest for listening evaluation.
- **REN-010:** Renderer tests MUST verify deterministic sample count, channel
  preservation, bounded amplitude, plan consistency, and source mismatch.

### 6.9 Diagnostics and validation

- **DIA-001:** Diagnostics MUST produce a beat/downbeat click track, waveform
  with beat/bar/section markers, beat-similarity matrix, recurrence/self-
  similarity matrix, branch overlay or graph view, distance histogram, and JSON
  report.
- **DIA-002:** Reports MUST flag weak beat tracking, unstable meter, clipping,
  sparse graph, excessive short jumps, disconnected jump regions, decoder
  fallback, empty feature windows, and source mismatch.
- **DIA-003:** Vocal-risk warnings MUST clearly identify whether they come from
  a proxy or a real vocal-activity model. A proxy MUST NOT be presented as vocal
  detection.
- **DIA-004:** `validate` MUST perform JSON Schema validation plus semantic checks
  for ordered times, valid indices, coverage, finite vectors, dimensions,
  fingerprints, edge constraints, and plan/sample consistency.
- **DIA-005:** CLI validation errors MUST use non-zero exit status and include a
  JSON output mode suitable for CI.
- **DIA-006:** Diagnostic generation MUST be headless and MUST use a writable
  project/temp cache on locked-down desktop environments.

### 6.10 Browser visualiser and live playback

- **WEB-001:** The UI MUST present one user-selected local audio file as its
  primary input. The loopback server MUST automatically create analysis and
  graph artifacts in a background job; the TypeScript application consumes
  those artifacts without requiring the user to locate or understand JSON.
- **WEB-002:** No asset, font, analytics request, API request, or telemetry may
  leave the machine during normal use.
- **WEB-003:** The UI MUST show waveform, beats, downbeats/bars, sections,
  current beat, jump edges, threshold/density summary, and warnings.
- **WEB-004:** Users MUST be able to select a beat, inspect its descriptor and
  ranked candidates, and audition a jump.
- **WEB-005:** Live playback MUST use Web Audio with at least 500 ms lookahead,
  scheduling the next source before the current beat ends. The scheduling
  decision uses the same traversal semantics as Python.
- **WEB-006:** The TypeScript traversal implementation MUST pass shared golden
  plan fixtures against the Python implementation for supported seeds.
- **WEB-007:** Interactive controls MUST include play/pause, seed, jump
  probability, density/threshold display, reverse-only, long-jump preference,
  and recent-target window.
- **WEB-008:** Playback MUST continue across a graph jump without re-decoding the
  whole source. Scheduling underruns and late decisions MUST be displayed and
  logged locally.
- **WEB-009:** The UI MUST degrade to visualisation/inspection when browser codec
  support cannot decode the selected audio.
- **WEB-010:** A `tonelab serve` command SHOULD host packaged static assets on
  loopback only and open no public network listener by default.

## 7. Artifact contracts

### 7.1 Common envelope

All artifacts MUST include:

```json
{
  "schema_version": "major.minor.patch",
  "artifact_type": "analysis|graph|plan|benchmark",
  "artifact_id": "sha256:<canonical-content-hash>",
  "created_utc": "RFC-3339 timestamp",
  "generator": {
    "name": "tonelab-engine",
    "version": "semantic version",
    "python": "runtime version",
    "platform": "platform identifier"
  }
}
```

`artifact_id`, `created_utc`, and other explicitly non-semantic provenance fields
MUST NOT participate in deterministic content IDs. Canonical key ordering,
number encoding, and exclusion rules MUST be documented and tested.

### 7.2 Analysis 1.1 additions

The existing 1.0 shape remains readable. Analysis 1.1 MUST add:

- `artifact_type`, `artifact_id`, and `source_fingerprint`;
- complete resolved `analysis_config` and feature/backend versions;
- decode metadata and signal-quality statistics;
- locally meaningful segment confidence;
- boundary descriptors;
- section method/version;
- counters for fallbacks/empty intervals;
- explicit meter state: `known`, `inferred`, `overridden`, or `unstable`.

### 7.2b Analysis 1.2 additions

Analysis 1.2 remains backward readable and MUST add, when local metre analysis
is applied:

- a `rhythm` block: `analysis_method`, `pulse_bpm`, scored `tactus_hypotheses`,
  `meter_summary`, and per-window hypothesis scores with band support and
  rhythmic novelty;
- `rhythm_regions`: ordered, classified regions with dominant/top-k hypotheses,
  confidence, margins, supporting bands, and crossover uncertainty bounds;
- per-beat `rhythm_region` and nullable `local_meter` projections (RHY-010);
- region-derived `bars` carrying `cycle_pulses`, `groups`, and `start_pulse`;
- `track.meter_summary` and rhythm-novelty contributions in section records.

Legacy analyses without these fields MUST continue to validate and to build
graphs through the legacy meter rule.

### 7.3 Graph 1.1 and 1.2 additions

Graph 1.1 MUST add:

- `artifact_type`, `artifact_id`, `analysis_artifact_id`;
- source fingerprint;
- named similarity profile and resolved weights;
- boundary score components;
- candidate counts after each rule;
- expanded degree, direction, section, and loop statistics.

Graph 1.2 adds `jump_semantics_version: branch-before-matched-beat-v1` and a
required `matched_source` on jump edges. For an `N`-beat analysis it satisfies
`matched_source = (source + 1) mod N`; meter compatibility and musical
similarity use `matched_source`, while rendering cuts after `source`.

Graphs built from Analysis 1.2 artifacts MUST additionally record
`cross_region_penalty` and `rhythm_compatibility_version` in `parameters`, and
jump components MUST expose the rhythm compatibility score, phase match,
ambiguity flag, confidence, and applied cross-region penalty.

### 7.4 Plan 1.0

The plan schema MUST be published before the interactive UI work starts. Each
decision records the played beat and the edge selected after it. Sample-specific
render data belongs in a nested `render` object so the same abstract traversal
can be compared across sample rates.

Implementation note: plan 1.1 freezes `beat-then-edge-v1`. An abstract stage
contains codec-independent decisions; a rendered stage adds half-open source and
output sample ranges. Sequential edges are sample-contiguous. Only jump/restart
edges receive hard, fixed, or adaptive boundary treatment. The full contract is
published in `docs/PLAN_SEMANTICS.md` and locked by a seed-7 golden fixture.

### 7.5 Compatibility rules

- Readers MUST reject unknown major versions.
- Readers SHOULD accept newer minor versions by ignoring unknown fields.
- Writers emit only the newest stable version unless `--schema-version` selects
  an older supported writer.
- Migrations MUST be pure, local, idempotent, and covered by golden fixtures.
- Expensive audio analysis MUST NOT be required to migrate metadata-only fields.

## 8. Configuration

CLI arguments override a TOML configuration file, which overrides named profile
defaults. The resolved configuration is stored in artifacts.

Required named profiles:

- `balanced` (default): baseline formula and target density 1.2;
- `conservative`: lower threshold/density and stronger boundary constraints;
- `exploratory`: higher density and long-jump preference;
- `reverse`: reverse-only branches suitable for guaranteed loop extension.

Configuration MUST cover analysis sample rate, tracker/backend and overrides,
segment/section parameters, feature versions, metric weights, graph filters,
traversal policy, crossfade policy, and diagnostic output. Unknown keys MUST be
errors, not silently ignored.

## 9. CLI completion contract

The final CLI MUST provide:

```text
tonelab analyze
tonelab build-graph
tonelab render-remix
tonelab make-plan
tonelab audition
tonelab click-track
tonelab diagnostics
tonelab compare-beats
tonelab validate
tonelab benchmark
tonelab migrate
tonelab serve
tonelab version
```

All commands MUST support `--help`. Long-running commands SHOULD support
`--quiet` and machine-readable `--json-status`. Existing artifacts MUST not be
overwritten unless `--force` is supplied. Writes MUST be atomic: write to a
temporary sibling, validate, then replace.

Expected exit codes:

- `0`: success;
- `2`: CLI usage/configuration error;
- `3`: decode/input error;
- `4`: schema or artifact mismatch;
- `5`: analysis/graph quality gate failure when strict mode is enabled;
- `6`: rendering/playback failure;
- `10`: unexpected internal error.

## 10. Non-functional requirements

### 10.1 Locality and privacy

- **NFR-LOC-001:** The complete pipeline MUST work with network access disabled.
- **NFR-LOC-002:** Runtime code MUST make no outbound network requests.
- **NFR-LOC-003:** Tests MUST include a no-network integration run.

### 10.2 Platforms and packaging

- **NFR-PLT-001:** CI MUST cover current Windows, macOS, and Ubuntu with Python
  3.11, 3.12, 3.13, and 3.14 where dependency wheels are available.
- **NFR-PLT-002:** `pip install -e ".[dev]"` and a non-editable wheel install
  MUST both work in clean environments.
- **NFR-PLT-003:** The default install MUST not require a C/C++ compiler.
- **NFR-PLT-004:** Optional backend failures MUST not break the default backend.

### 10.3 Performance

On a documented reference machine with a four-core 2022-or-newer laptop CPU:

- **NFR-PERF-001:** Default analysis of a five-minute stereo 44.1 kHz track MUST
  complete in no more than 1.0x track duration and use less than 1.0 GiB peak
  resident memory.
- **NFR-PERF-002:** Exact graph construction for 1,500 beats MUST complete in
  under 30 seconds and use less than 512 MiB additional memory.
- **NFR-PERF-003:** Offline rendering MUST sustain at least 10x real time.
- **NFR-PERF-004:** Browser scheduling MUST report fewer than one late boundary
  per 10,000 boundaries in a 30-minute automated run on the reference machine.

Performance gates SHOULD be tracked as regressions before they become blocking.

### 10.4 Reproducibility

- **NFR-REP-001:** Analysis and graph numeric output MUST be deterministic within
  a platform for fixed dependencies/configuration.
- **NFR-REP-002:** Cross-platform numeric tolerances MUST be defined for feature
  arrays; semantic indices and seeded traversal decisions MUST match exactly.
- **NFR-REP-003:** Every benchmark result MUST record git revision, dependency
  versions, platform, profile, sample fingerprint, and seed.

### 10.5 Code quality

- Public functions MUST have type hints and docstrings.
- Core metric/traversal functions SHOULD be side-effect free.
- No single module should combine CLI, DSP, persistence, and rendering concerns.
- Static checking and linting MUST run in CI; exact tool choice may be Ruff plus
  Pyright or mypy.
- Test coverage MUST be at least 85% for `similarity`, `graph_builder`,
  `traversal`, `schema`, and `render_remix` combined. DSP numerical code is
  judged primarily by behavioural fixtures rather than line coverage.

## 11. Validation corpus

Every release candidate MUST process every file currently present in `samples/`:

1. `08 The Great Escape.mp3`
2. `09 Pumping on Your Stereo.mp3`
3. `10 S.M.L.mp3`
4. `10 Violently Happy.mp3`
5. `HOME - Before The Night - 01 We're Finally Landing.mp3`

The files are test inputs and MUST NOT be copied into distributions or CI
artifacts unless repository licensing explicitly permits it. Local benchmark
manifests identify them by fingerprint, not by assuming filenames.

The committed public test suite MUST also generate royalty-free synthetic cases:

- 60, 90, 120, and 180 BPM click/pulse tracks;
- 3/4 and 4/4 with downbeat accents;
- tempo drift and a single tempo change;
- swing, syncopation, silence, and clipped input;
- repeated A/B harmonic and timbral sections;
- stereo signals with anti-phase and channel-specific transients;
- rubato/weak-onset failure cases.

## 12. Quality metrics and gates

### 12.1 Automated musical-time metrics

For synthetic annotated fixtures:

- beat F-measure with 70 ms tolerance MUST be at least 0.95 for regular pulses;
- downbeat F-measure MUST be at least 0.90 for explicit 3/4 and 4/4 accents;
- estimated tempo MUST be within 2% after accepting documented half/double
  alternatives;
- segment coverage gaps/overlaps MUST be below one analysis hop;
- no emitted numeric field may be NaN or infinity.

These thresholds apply to deterministic synthetic fixtures, not all commercial
music.

### 12.2 Graph gates per sample

Under the `balanced` profile, each real sample SHOULD achieve:

- at least 0.5 branches per beat unless strict distance quality prevents it;
- branches on at least 25% of beats;
- median temporal span of at least four bars;
- fewer than 35% of branches within two bars;
- no invalid meter-position edge in strict-meter mode;
- no duplicate target neighbourhood for one source;
- at least one reverse edge capable of extending playback, unless forward-only
  mode is requested.

Failure is not repaired by silently lowering quality. It produces a warning,
stored candidate diagnostics, and an explicit relaxed-profile option.

### 12.3 Listening-test protocol

For each sample and profile:

1. inspect/listen to the click track;
2. render the best five, median five, and worst five accepted jump auditions;
3. render three two-minute mixes using seeds 1, 42, and 2026;
4. score each transition from 1-5 for timing, harmonic continuity, timbral
   continuity, loudness continuity, vocal/phrase damage, and overall quality;
5. store edge IDs, seed, artifact IDs, profile, and free-text notes;
6. retain failures as a regression dataset.

The 1.0 release gate is:

- median overall accepted-edge score at least 3.5/5;
- at least 80% of accepted transitions score 3/5 or better overall;
- no sample has more than 10% transitions rated 1/5 for timing;
- the boundary-aware renderer improves or ties the baseline hard/equal-power
  cut in at least 70% of paired ratings.

At least two listeners are preferred. If only one is available, the report MUST
say so and the deterministic audition set must be retained for later review.

### 12.4 Reliability gates

- All unit/integration/schema tests pass on supported platforms.
- Every sample completes analyze -> graph -> validate -> 10-minute render.
- Every rendered WAV has exact requested sample count and correct channels.
- Repeating the same seed produces the same plan artifact ID.
- Different seeds produce a measurably different plan when branches exist.
- A 60-minute live/browser soak test completes without a fatal error.

## 13. Milestones and acceptance criteria

### M0: baseline hardening

Deliverables:

- source fingerprint and artifact linkage;
- atomic JSON/WAV writes and full semantic validation;
- exact-duration render regression test;
- local segment confidence fix;
- tempo/meter/downbeat overrides;
- configuration/profile loader;
- complete sample-corpus benchmark command and manifest;
- Windows/macOS/Linux CI and lint/type checks.

Acceptance:

- all **ING**, **RHY-001..004**, **STR-001..004**, **DIA-004..006**, and
  compatibility requirements pass;
- all five local samples complete analysis/graph/validation;
- no existing command syntax breaks.

### M1: transition-quality renderer

Deliverables:

- boundary descriptors and `Dtransition`;
- plan schema and `make-plan`;
- adaptive crossfade/zero-crossing/gain metadata;
- exact sample-count renderer;
- selected-edge and best/worst audition commands;
- expanded graph statistics and cycle suppression.

Acceptance:

- **SIM-003**, **GRF-002**, **TRV-006..008**, and all **REN** requirements pass;
- deterministic golden plans pass;
- listening protocol shows the required paired improvement or produces a
  documented metric/profile revision before proceeding.

### M2: analysis quality

Deliverables:

- improved recurrence-based section detection;
- silence/low-information detection;
- half/double-tempo diagnostics;
- optional high-quality beat/downbeat backend;
- pluggable CQT/HPCP and vocal-risk feature experiment;
- labelled synthetic benchmark expansion.

Acceptance:

- synthetic beat/downbeat gates pass;
- optional backend can be absent without affecting default install;
- section and vocal proxy limitations are explicit in artifacts/UI;
- all sample graphs meet targets or have reviewed, reproducible exceptions.

### M3: browser visualiser and live player

Deliverables:

- TypeScript static application;
- waveform/beat/bar/section/edge view;
- candidate inspector and audition;
- Web Audio lookahead scheduler and local controls;
- shared Python/TypeScript traversal golden tests;
- loopback-only `serve` command and packaged web assets.

Acceptance:

- all **WEB** requirements pass in current Chromium, Firefox, and WebKit where
  codec support permits;
- no runtime network requests occur;
- 60-minute soak test and cross-language plan fixtures pass.

### M4: performance and release qualification

Deliverables:

- profiling and memory reductions;
- optional ANN path for long inputs;
- complete benchmark/listening report;
- user and developer documentation;
- migration documentation and changelog;
- signed/versioned wheel and source distribution.

Acceptance:

- all blocking NFR and reliability gates pass;
- all five provided samples have stored benchmark summaries and reviewed
  diagnostic artifacts;
- no P0/P1 defects remain;
- installation and end-to-end quickstart are verified from a clean machine.

## 14. Work breakdown and recommended order

1. Introduce canonical artifact models, fingerprinting, validation, and atomic
   writes before adding fields elsewhere.
2. Move all magic values into validated profiles while preserving current
   defaults.
3. Fix baseline correctness issues and establish all-sample benchmark reports.
4. Add boundary features, then transition metric components, then auditioning.
5. Stabilise plan semantics/schema and exact renderer before writing a second
   traversal implementation in TypeScript.
6. Improve beat/section quality behind backend interfaces and measure changes
   with golden fixtures and listening sets.
7. Build the visualiser first as an artifact inspector; add scheduled playback
   only after Python plan semantics have golden tests.
8. Profile only after quality gates exist, preserving exact mode as the oracle
   for ANN experiments.

## 15. Issue template and traceability

Every implementation issue should include:

```text
Requirement IDs:
User-visible outcome:
Artifact/schema impact:
Algorithm/config decision:
Tests to add:
Sample-corpus validation:
Performance impact:
Documentation/migration impact:
Definition of done:
```

A release checklist MUST map every requirement ID to one of:

- automated test;
- benchmark/listening evidence;
- manual platform verification;
- explicitly deferred with rationale.

## 16. Definition of done for ToneLab 1.0

ToneLab 1.0 is complete only when:

1. M0-M4 acceptance criteria pass;
2. all required artifact schemas and migrations are published and tested;
3. all five provided samples complete the full local CLI workflow and a
   10-minute seeded render;
4. the real-sample listening gates are met and the report is reproducible;
5. the browser visualiser/player passes cross-language traversal and soak tests;
6. supported-platform clean-install tests pass without a compiler or network at
   runtime;
7. exact commands from the README work from a clean checkout; and
8. limitations—especially meter inference, vocal transitions, codec support,
   and non-semantic section labels—remain prominent and honest.

## 17. Post-1.0 capability roadmap

These capabilities are required design directions, but they do not weaken the
1.0 correctness and listening gates. Each must extend the same versioned
artifact contracts rather than creating a private parallel analysis format.

### 17.1 Scoped key and scale detection

- **FUT-KEY-001:** Key estimation MUST accept an explicit time scope: beat range,
  bar, detected section, arbitrary interval, or entire track.
- **FUT-KEY-002:** Results MUST contain tonic, mode/scale hypothesis, confidence,
  pitch-class distribution, tuning reference, algorithm/version, and an
  `unknown`/ambiguous result. A single forced label is not acceptable.
- **FUT-KEY-003:** Beat-sized scopes SHOULD expose note/pitch-class activity and
  harmonic compatibility rather than claim a stable key from too little audio.
- **FUT-KEY-004:** Initial 24-key major/minor detection MAY use aggregated chroma
  and published key templates. Pentatonic, modal, harmonic/melodic minor, and
  named scales such as Hungarian minor require a versioned scale-template bank
  and multi-hypothesis scores.

### 17.2 Nondestructive pitch and mode transformation

- **FUT-PITCH-001:** Every transformation MUST be a separate, seeded render plan
  that references source analysis IDs; detected pitches and source audio remain
  immutable.
- **FUT-PITCH-002:** Chromatic transposition and mode/scale conversion are
  distinct. Major-to-minor or pentatonic-to-Hungarian-minor MUST use an explicit
  pitch-class mapping/rule set, not one global semitone shift.
- **FUT-PITCH-003:** A selector chooses affected beat/bar/section scopes and note
  classes. The plan records source and destination pitch classes, cents or
  semitones, confidence threshold, overlap policy, DSP backend/version, formant
  policy, and fallback for ambiguous/polyphonic material.
- **FUT-PITCH-004:** Polyphonic note-selective changes MUST disclose isolation
  limits. A future source-separation backend may sit behind the same transform
  contract; whole-mixture shifting is not a substitute for note remapping.

### 17.3 Composable views

- **FUT-VIEW-001:** A view is a nondestructive projection over analysis, graph,
  plan, or transform artifacts. It may select, filter, order, group, connect, or
  visually encode atoms without changing their canonical identities.
- **FUT-VIEW-002:** Built-in ordering keys SHOULD include chronology, similarity
  to a reference, loudness, dominant pitch class, key compatibility, confidence,
  section, timbre, spectral properties, and graph connectivity.
- **FUT-VIEW-003:** View operators MUST compose deterministically and serialize
  as a small view artifact so an experiment can be shared and replayed.
- **FUT-VIEW-004:** Views and render/traversal policy remain separate: ordering
  beat entities by loudness does not rewrite the source beat timeline.

### 17.4 Extension and experiment API

- **FUT-EXT-001:** Publish a stable local library API plus JSON/JSONL event stream
  for loading artifacts, querying atoms, resolving source sample ranges,
  applying views, traversing graphs, and reporting trigger events.
- **FUT-EXT-002:** Extension points MUST be capability-based interfaces for
  analysis backends, descriptors, similarity terms, graph policies, transforms,
  views, renderers, and event sinks. Extensions declare versions and required
  fields and cannot mutate artifacts in place.
- **FUT-EXT-003:** The “beat balls down a slope” experiment MUST be possible by
  mapping each stable beat ID to an entity whose collision requests an audio
  trigger, without importing browser UI or private DSP internals.
- **FUT-EXT-004:** Trigger scheduling MUST specify latency, overlap, polyphony,
  voice stealing, gain, and clock semantics so physics/game experiments remain
  reproducible.

### 17.5 Classic Infinite Jukebox view

- **FUT-JUKE-001:** Provide a donut view with chronological beats around the
  circumference, current-position animation, bar/section encoding, jump arcs,
  and selectable beats/edges.
- **FUT-JUKE-002:** Users can click a beat or edge to request a deterministic
  jump, enable infinite traversal, change branch probability, inspect the chosen
  edge, and return to chronological playback.
- **FUT-JUKE-003:** The donut is one composable view over the shared player and
  graph contracts, not a second playback engine. Its decisions retain the same
  seeded plan semantics and event log as other views.

### 17.6 Wildcards research item

“Wildcards” remains deliberately open pending a concrete interaction design.
The leading interpretation is a selector language for sets such as “any beat in
this key”, “all loud downbeats”, “any target except this section”, or “every F♯
activity atom”. A second interpretation is a dynamic graph edge whose target is
resolved from a predicate at trigger time. Before implementation this item MUST
define syntax, deterministic resolution, empty/multiple-match behaviour, safety
limits, and whether wildcards select atoms, transforms, views, or traversal
targets. It MUST NOT become unrestricted code execution inside profile files.
