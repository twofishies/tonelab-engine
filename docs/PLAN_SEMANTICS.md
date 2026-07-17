# ToneLab plan semantics 1.1

Status: frozen for the browser/live-playback implementation.

## One decision, one played beat, one outgoing edge

`plan_semantics_version` is `beat-then-edge-v1`.

Each decision means:

1. play `beat_index` using its analysis start and duration;
2. after that beat, follow the recorded `edge`;
3. the next played beat is `next_beat`, which must equal `edge.target`.

`edge.source` must equal `beat_index`. `edge.type` and `decision_after` must
match. A jump `i -> j` therefore means that beat `i` is heard, then playback
begins at beat `j`. Neither Python nor the browser may reinterpret the target as
`j + 1`.

Graph 1.2 separates the playable edge source from the beat used to find the
match. For a jump edge:

- `source` is the beat heard immediately before the cut;
- `matched_source` is the next chronological beat, `(source + 1) mod N`, whose
  musical content was compared with `target`;
- `target` replaces `matched_source` in playback.

Thus a match between 8:4 and 20:4 is represented as an edge from 8:3 to 20:4.
The plan still plays its source beat then follows its edge, yielding 8:1, 8:2,
8:3, 20:4 rather than playing both 8:4 and 20:4. At track end, the final beat is
the predecessor of beat zero, so the same rule also supports scored looping.

## Abstract and rendered stages

Both stages use plan schema 1.1 and the same ordered decisions.

- `stage: abstract` contains seeded traversal decisions only. It is independent
  of codec, source sample rate, channels, and renderer.
- `stage: rendered` adds concrete sample placement and transition treatment.

`tonelab make-plan` creates an abstract artifact. `tonelab render-remix` creates
a rendered artifact and WAV. Artifact IDs differ because rendering is semantic
additional content; both remain bound to the same analysis and graph IDs.

## Sample ranges

All sample ranges are zero-based, integer, and half-open:

```text
[source_start_sample, source_end_sample)
[output_start_sample, output_end_sample)
```

The first output starts at zero. For an incoming overlap of `N` samples:

```text
current.output_start = previous.output_end - N
```

The final decision's output end equals the top-level output `sample_count`.
Rendered duration equals requested duration to one sample.

## Sequential boundaries

When an edge is sequential and source ranges are adjacent (allowing a one-sample
rounding correction), the renderer uses:

- `mode: sample_contiguous`;
- zero overlap;
- zero gain adjustment;
- zero source adjustment;
- only the possible one-sample target correction needed for contiguity.

This preserves the original decoded waveform and prevents fades from damaging
normal playback.

## Jump and fallback boundaries

`boundary_mode` controls discontinuous edges only:

- `adaptive`: bounded cut search, variable equal-power overlap, and bounded
  target-entry gain ramp;
- `fixed`: configured equal-power overlap without cut/gain adjustment;
- `hard`: no overlap or adjustment, retained for controlled comparison.

Adaptive defaults:

- cut search: ±3 ms;
- overlap range: 4–30 ms, starting from 10 ms;
- target-entry gain: at most ±3 dB, returning to unity over 50 ms;
- global output peak ceiling: 0.999.

The fade responds to stored boundary loudness, spectral, waveform, and target
transient information. Every chosen cut, adjustment, overlap, gain, component,
and safety-gain value is recorded in `transition_render` or top-level `render`.

## Determinism

Abstract decisions are deterministic for fixed analysis ID, graph ID, traversal
configuration, duration, seed, ToneLab minor version, and the recorded
`tonelab.xorshift32-v1` generator. This generator is specified as unsigned
32-bit operations so Python and browser traversal produce identical decisions.
The committed golden fixture locks the expected beat/edge sequence for seed 7
in both runtimes.

Rendering is deterministic for a fixed abstract decision sequence, decoded PCM
fingerprint, renderer configuration, NumPy version family, and platform floating
point behaviour. Source fingerprints prevent accidental rendering against a
different decode.

## Compatibility

Readers accept rendered plan 1.0 artifacts. Plan 1.1 is the first version with
explicit stages, edge objects, jump-only treatment, and frozen sample semantics.
Unknown major versions must be rejected. The browser implementation targets
`beat-then-edge-v1` and must refuse unknown semantics versions.
