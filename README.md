# ToneLab Engine

ToneLab is a fully local, inspectable analogue of the parts of Echo Nest audio
analysis used by Infinite/Eternal Jukebox. It finds beats and onset-bounded
segments, extracts beat-synchronous musical descriptors, builds a graph of
plausible non-sequential jumps, and renders deterministic remixes. It does not
use Spotify, a cloud service, or a remote model.

This is an honest Phase 1/2 MVP, not an Echo Nest clone. The rhythm tracker is
a deliberately lightweight heuristic; bar structure comes from region-aware
local metre analysis that reports its own ambiguity instead of forcing one time
signature. The generated JSON keeps raw, human-readable features and records
all graph tuning parameters so quality failures can be investigated rather than
hidden.

## Setup

Python 3.11 or newer is required. A dedicated virtual environment is strongly
recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
```

`soundfile` uses its bundled libsndfile on normal pip installations and can
decode common WAV/FLAC/OGG files and MP3 on current builds. If a particular
MP3 codec is unavailable, convert it locally with ffmpeg first.

## Reproducible workflow

```bash
tonelab analyze "samples/10 Violently Happy.mp3" --out analysis.json
tonelab build-graph analysis.json --out graph.json
tonelab make-plan analysis.json graph.json --minutes 10 --seed 42 \
  --out abstract-plan.json
tonelab render-remix "samples/10 Violently Happy.mp3" analysis.json graph.json \
  --minutes 10 --seed 42 --out remix.wav --plan-out jump-plan.json
tonelab diagnostics "samples/10 Violently Happy.mp3" analysis.json graph.json \
  --out-dir diagnostics
tonelab compare-beats analysis.json 32 104
tonelab audition "samples/10 Violently Happy.mp3" analysis.json graph.json \
  --best 5 --median 5 --worst 5 --out-dir auditions
tonelab paired-audition "samples/10 Violently Happy.mp3" analysis.json graph.json \
  --best 5 --median 5 --worst 5 --out-dir paired-auditions
tonelab validate analysis.json graph.json
tonelab serve --port 8765

# Run or resume the complete bundled-sample acceptance workload
tonelab benchmark samples --out-dir artifacts/benchmark-balanced
```

The benchmark command is resumable. It analyzes every supported file in the
directory, builds and validates its graph, produces diagnostics and 15
best/median/worst auditions, renders three seeded two-minute mixes plus one
ten-minute reliability mix, and writes `manifest.json` and `report.md`. Existing
valid stage outputs are reused; pass `--force` only when a clean rerun is
intentional. The generated ratings templates must still be scored by a human
before listening-quality gates can pass.

Rhythm backend and override examples:

```bash
# Direct downbeat decoding when a compatible local madmom install is present
tonelab analyze song.wav --rhythm-backend madmom --out analysis-madmom.json

# Essentia multifeature beats with ToneLab's meter-phase inference
tonelab analyze song.wav --rhythm-backend essentia --out analysis-essentia.json

# Exact manual grid: 123 BPM, 4/4, first downbeat at 0.2786 seconds
tonelab analyze song.wav --tempo 123 --meter 4 --first-downbeat 0.2786 \
  --out analysis-overridden.json

# Compare installed backends; unavailable optional packages are reported cleanly
tonelab compare-rhythm song.wav --out rhythm-comparison.json

# Local metre analysis is on by default; disable it to keep the legacy
# single-metre bar projection
tonelab analyze song.wav --no-local-meter --out analysis-legacy.json
```

Analysis 1.2 tracks metre locally instead of assuming one time signature.
Windowed multiband accent evidence is scored against simple and additive metre
templates (for example `7 = 2+2+3`), then decoded into classified rhythm
regions: `metered`, `ambiguous`, `polymetric`, or `metric_crossover`. Each beat
carries its region and a confidence-scored `local_meter` projection;
`beat_in_bar`/`bar_index` are `null` when no bar position is defensible, so
ambiguity is reported rather than invented. Forcing `--meter` or
`--first-downbeat` disables local metre analysis for that run.

The built-in backend is always available. The optional madmom adapter uses its
RNN downbeat activations and DBN decoder for 3/4 and 4/4; madmom is old and may
require a separate compatible Python environment, especially on Windows. The
optional Essentia adapter uses `RhythmExtractor2013(method="multifeature")` at
the required 44.1 kHz and then applies ToneLab's meter heuristic because
Essentia's documented meter estimator is experimental. Neither adapter silently
falls back. See the official [madmom downbeat documentation](https://madmom.readthedocs.io/en/latest/modules/features/downbeats.html)
and [Essentia RhythmExtractor2013 reference](https://essentia.upf.edu/reference/std_RhythmExtractor2013.html).

The same commands work without installation via `python -m tonelab`.

## Versioned configuration profiles

The public analysis, similarity, graph, traversal, and rendering policies now
live in four packaged TOML profiles: `balanced` (default), `conservative`,
`exploratory`, and `reverse`. Inspect one with:

```bash
tonelab profile list
tonelab profile show conservative
tonelab build-graph analysis.json --profile conservative --out graph.json
```

A strict partial TOML file can override a named profile. Command-line values
win over that file, and unknown TOML keys are errors:

```toml
profile = "balanced"

[graph]
target_branches = 0.9

[similarity]
whole_mix = 0.7
boundary_mix = 0.3
```

Use it with `--config experiment.toml`. Resolved policy values—not the local
configuration path—are embedded in generated artifacts for reproducibility.

## Browser visualiser and live player

Run `tonelab serve` and open the printed loopback URL. Choose one local audio
file; Graph Room automatically runs ToneLab analysis and graph construction in
a background job, then fills the visualiser when the track is ready. It provides:

- a decoded waveform with beat/downbeat/section overlays;
- outgoing jump arcs and ranked boundary/whole-score inspection per beat;
- automatic local rhythm, feature, boundary, and jump-map preparation;
- deterministic browser traversal using the same committed seed-7 golden
  fixture as Python;
- Web Audio lookahead playback with live probability, ramp, recent-target,
  long-jump, seed, and reverse-only controls;
- friendly progress and codec/error fallback without exposing artifact setup.

The server binds only to `127.0.0.1`. Uploaded audio is written to a private
temporary directory only long enough to analyze it, then removed; no request
leaves the machine. Live playback uses a bounded 12 ms overlap at discontinuous
edges for responsiveness. The offline adaptive renderer remains the reference
for audition and export quality.

To change browser code, install and verify its single pinned development tool:

```bash
cd web
npm install
npm test
```

Output files are never silently replaced. Add `--force` to an artifact-producing
command when replacement is intentional. Rendering verifies that the decoded
input PCM matches the fingerprint stored by analysis; the explicit
`--allow-source-mismatch` escape hatch is intended only for investigated codec
or source substitutions.

Useful graph controls include `--threshold`, `--target-branches`,
`--min-separation`, `--reverse-only`, `--meter-alignment-strength`, and
`--cross-region-penalty`. Strength `1` (default) requires the replacement and
target to occupy the same beat in the bar; `0` ignores bar position, with
intermediate values applying a preference. With local metre data the strict
rule becomes a confidence-aware compatibility score: uncertain or ambiguous
beats are penalised gently toward neutral instead of being rejected, and only
confidently incompatible positions are excluded. Jumps crossing rhythm-region
boundaries pay the configurable cross-region penalty.
The browser exposes the same control as **Match beat in bar** and rebuilds only
the graph when it changes. With no explicit threshold, the builder chooses an
auditable threshold that approaches
the requested average jump density while retaining per-source caps.

Jump similarity describes replacement of an upcoming beat. If 8:4 matches
20:4, the graph branches after 8:3 so the listener hears 8:1,2,3 then 20:4—not
8:4 followed by a duplicate-sounding 20:4. Graph artifacts retain both the
playable `source` and the evidence-bearing `matched_source`.

## Outputs

- `analysis.json`: track metadata, bars, beats, optional tatums/sections,
  onset-bounded segments, raw beat descriptors, decoded-PCM fingerprint, and a
  canonical semantic artifact ID. Analysis 1.2 adds a `rhythm` block (pulse,
  tactus hypotheses, windowed metre scores) plus classified `rhythm_regions`
  and per-beat local metre projections.
- `graph.json`: sequential edges, scored jump edges, formula/normalisation
  metadata, diagnostics, graph statistics, and its bound analysis artifact ID.
- New analyses store versioned 80 ms entry/exit descriptors. Graph jump distance
  blends 80% whole-beat similarity with 20% directional source-exit to
  target-entry boundary compatibility.
- `jump-plan.json`: deterministic edit decision list with source and output
  times, concrete sample placement, and bound analysis/graph IDs.
- `abstract-plan.json`: codec-independent seeded beat/edge decisions suitable
  for golden tests and browser parity.
- `remix.wav`: beat-synchronous local render with sample-contiguous sequential
  playback and adaptive equal-power treatment at discontinuous edges.
- diagnostics: beat click track (with a distinct click for metrically
  ambiguous beats), waveform/beat plot, beat similarity matrix,
  self-similarity plot, branch-distance histogram, metre-posterior heatmap,
  metre trajectories with region overlay and rhythmic novelty, per-band
  support plot, and a machine-readable report including a rhythm-region
  summary.
- `auditions/`: selected or ranked context WAVs plus a canonical manifest with
  every score component and exact source ranges, and an editable five-point
  listening-ratings template bound to the manifest ID.
- `paired-auditions/`: blinded A/B clips comparing the boundary-ranked target
  against the best whole-beat-only target for the same source beat, a canonical
  assignment manifest, and a preference template accepting `a`, `b`, or `tie`.
- `rhythm-comparison.json`: availability, tempo/meter/confidence summaries, and
  pairwise beat/downbeat agreement for each installed local backend.
- `artifacts/benchmark-balanced/`: a canonical, resumable corpus manifest,
  compact Markdown report, per-track diagnostics/auditions, seeded mixes, and
  long reliability renders. Benchmark metadata records the source fingerprint,
  profile, seeds, platform, dependency versions, and Git revision.

See [ARCHITECTURE.md](ARCHITECTURE.md) for algorithms, the exact distance
formula, phases, validation strategy, known risks, and future work.

See [SPEC.md](SPEC.md) for the normative requirements, artifact contracts,
quality gates, milestone acceptance criteria, and definition of done for the
rest of the project.

See [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) for completed slices,
remaining milestone work, and the next implementation handoff.

See [docs/PLAN_SEMANTICS.md](docs/PLAN_SEMANTICS.md) for the frozen 1.1
beat-then-edge contract, abstract/rendered stages, and sample-placement rules.
