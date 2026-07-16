# Implementation status

## Current workstream: reproducibility foundation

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
- full all-sample benchmark orchestration;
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

- run paired whole-beat-versus-boundary listening passes on every sample;
- retain structured ratings and tune only from reproducible audition evidence;
- implement adaptive crossfades after the fixed 10 ms baseline is rated.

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

## Next workstream: freeze plan/render semantics before browser work

Complete adaptive/recorded boundary treatment, formalise the final plan schema,
add golden plan fixtures, score the audition templates, and close remaining M1
acceptance gaps. The browser visualiser/player remains intentionally blocked
until those semantics are frozen.
