import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { makeDecisionSequence, PortableRng } from "../tonelab/web_static/traversal.js";

const beats = Array.from({ length: 8 }, (_, index) => ({ index, start: index * 0.5, duration: 0.5 }));
const sequential = Array.from({ length: 7 }, (_, source) => ({ type: "sequential", source, target: source + 1, score: 1 }));
const jumps = [
  { type: "jump", source: 1, target: 5, score: 0.90, distance: 0.10, temporal_distance_beats: 4, components: {} },
  { type: "jump", source: 3, target: 0, score: 0.80, distance: 0.20, temporal_distance_beats: -3, components: {} },
  { type: "jump", source: 5, target: 2, score: 0.70, distance: 0.30, temporal_distance_beats: -3, components: {} },
  { type: "jump", source: 7, target: 0, score: 0.95, distance: 0.05, temporal_distance_beats: -7, components: {} },
];
const analysis = { beats };
const graph = { edges: [...sequential, ...jumps] };
const decisions = makeDecisionSequence(analysis, graph, 8, 7).map((item) => ({
  beat_index: item.beat_index,
  decision_after: item.decision_after,
  next_beat: item.next_beat,
  edge_type: item.edge.type,
}));
const fixtureUrl = new URL("../tests/golden/plan_seed_7.json", import.meta.url);
const expected = JSON.parse(await readFile(fixtureUrl, "utf8"));
assert.equal(PortableRng.generatorName, "tonelab.xorshift32-v1");
assert.deepEqual(decisions, expected);
console.log(`browser golden traversal: ${decisions.length} decisions match Python fixture`);
