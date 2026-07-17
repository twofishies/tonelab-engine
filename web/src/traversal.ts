export type Beat = {
  index: number;
  start: number;
  duration: number;
  confidence?: number;
  beat_in_bar?: number;
  bar_index?: number;
  descriptor?: Record<string, unknown> & {
    loudness_db?: number;
    pitches?: number[];
    spectral?: number[];
    boundary?: {
      entry?: Record<string, number>;
      exit?: Record<string, number>;
    };
  };
};

export type Edge = {
  type: "sequential" | "jump" | "restart_fallback";
  source: number;
  matched_source?: number;
  target: number;
  score: number;
  distance?: number;
  temporal_distance_beats?: number;
  components?: Record<string, number>;
};

export type AnalysisArtifact = {
  schema_version?: string;
  artifact_type?: string;
  artifact_id?: string;
  source_fingerprint?: { value?: string };
  track?: Record<string, unknown> & {
    filename?: string;
    duration?: number;
    tempo?: number;
    tempo_confidence?: number;
    meter?: number;
    meter_confidence?: number;
    rhythm_backend?: string;
  };
  beats: Beat[];
  bars?: Array<{ start: number; duration: number }>;
  sections?: Array<{ start: number; duration: number; confidence?: number }>;
  warnings?: string[];
};

export type GraphArtifact = {
  schema_version?: string;
  artifact_type?: string;
  artifact_id?: string;
  analysis_artifact_id?: string;
  beat_count?: number;
  edges: Edge[];
  statistics?: Record<string, unknown>;
  parameters?: Record<string, unknown>;
  warnings?: string[];
};

export type TraversalConfig = {
  baseProbability: number;
  probabilityRamp: number;
  maximumProbability: number;
  recentTargetWindow: number;
  longBranchPreference: number;
  reverseOnly: boolean;
  endless: boolean;
  endlessLongBranchPreference: number;
  endlessLookbackBeats: number;
};

export const defaultTraversalConfig: TraversalConfig = {
  baseProbability: 0.12,
  probabilityRamp: 0.07,
  maximumProbability: 0.75,
  recentTargetWindow: 16,
  longBranchPreference: 0.20,
  reverseOnly: false,
  endless: false,
  endlessLongBranchPreference: 1.0,
  endlessLookbackBeats: 48,
};

export type Decision = {
  step: number;
  beat_index: number;
  source_start: number;
  source_duration: number;
  output_start: number;
  decision_after: Edge["type"];
  next_beat: number;
  branch_probability: number;
  edge_score: number | null;
  edge: Edge;
};

export class PortableRng {
  static readonly generatorName = "tonelab.xorshift32-v1";
  private state: number;

  constructor(seed: number) {
    this.state = ((Math.trunc(seed) >>> 0) ^ 0x9e3779b9) >>> 0;
    if (this.state === 0) this.state = 0x6d2b79f5;
  }

  nextU32(): number {
    let value = this.state;
    value = (value ^ (value << 13)) >>> 0;
    value = (value ^ (value >>> 17)) >>> 0;
    value = (value ^ (value << 5)) >>> 0;
    this.state = value;
    return value;
  }

  random(): number {
    return this.nextU32() / 4_294_967_296;
  }

  weightedIndex(weights: number[]): number {
    const total = weights.reduce((sum, value) => sum + value, 0);
    if (!(total > 0)) throw new Error("weights must have a positive sum");
    const threshold = this.random() * total;
    let cumulative = 0;
    for (let index = 0; index < weights.length; index += 1) {
      cumulative += weights[index] ?? 0;
      if (threshold < cumulative) return index;
    }
    return weights.length - 1;
  }
}

export class TraversalSession {
  private readonly jumps = new Map<number, Edge[]>();
  private readonly rng: PortableRng;
  private recent: number[] = [];
  private skippedOpportunities = 0;
  private outputTime = 0;
  private step = 0;
  private current: number;

  constructor(
    private readonly analysis: AnalysisArtifact,
    graph: GraphArtifact,
    seed: number,
    private config: TraversalConfig = { ...defaultTraversalConfig },
    startBeat = 0,
  ) {
    this.current = startBeat;
    this.rng = new PortableRng(seed);
    for (const edge of graph.edges) {
      if (edge.type !== "jump") continue;
      const list = this.jumps.get(edge.source) ?? [];
      list.push(edge);
      this.jumps.set(edge.source, list);
    }
  }

  updateConfig(config: TraversalConfig): void {
    this.config = config;
    if (this.recent.length > config.recentTargetWindow) {
      this.recent = this.recent.slice(-config.recentTargetWindow);
    }
  }

  next(maximumDuration = Number.POSITIVE_INFINITY): Decision | null {
    const beats = this.analysis.beats;
    const beat = beats[this.current];
    if (!beat) return null;
    const remaining = maximumDuration - this.outputTime;
    const sourceDuration = Math.min(beat.duration, remaining);
    if (!(sourceDuration > 0)) return null;
    let available = (this.jumps.get(this.current) ?? []).filter(
      (edge) => !this.config.reverseOnly || edge.target < edge.source,
    );
    const fresh = available.filter((edge) => !this.recent.includes(edge.target));
    if (fresh.length) available = fresh;
    const endlessAtEnd = this.config.endless && this.current >= beats.length - 1;
    if (endlessAtEnd && available.length === 0) {
      const lookback = Math.min(this.config.endlessLookbackBeats, this.current + 1);
      const pool: Edge[] = [];
      for (let nearby = this.current; nearby > this.current - lookback; nearby -= 1) {
        for (const edge of this.jumps.get(nearby) ?? []) {
          if (edge.target < nearby && !this.recent.includes(edge.target)) pool.push(edge);
        }
      }
      if (pool.length) available = pool;
    }
    const probability = Math.min(
      this.config.maximumProbability,
      this.config.baseProbability + this.skippedOpportunities * this.config.probabilityRamp,
    );
    const forced = this.current >= beats.length - 1;
    const takeJump = available.length > 0 && (forced || this.rng.random() < probability);
    let nextBeat = this.current + 1;
    let decisionAfter: Edge["type"] = "sequential";
    let edgeScore: number | null = null;
    let edge: Edge = { type: "sequential", source: this.current, target: nextBeat, score: 1 };
    if (takeJump) {
      const spans = available.map((candidate) =>
        Math.abs(candidate.temporal_distance_beats ?? candidate.target - this.current),
      );
      const maximumSpan = Math.max(...spans, 1);
      const branchPref = endlessAtEnd
        ? this.config.endlessLongBranchPreference
        : this.config.longBranchPreference;
      const weights = available.map((candidate, index) =>
        Math.max(1e-6, candidate.score)
        * (1 + branchPref * (spans[index] ?? 0) / maximumSpan),
      );
      const chosen = available[this.rng.weightedIndex(weights)];
      if (!chosen) throw new Error("weighted edge selection failed");
      edge = { ...chosen };
      nextBeat = chosen.target;
      edgeScore = chosen.score;
      decisionAfter = "jump";
      this.recent.push(nextBeat);
      this.recent = this.recent.slice(-this.config.recentTargetWindow);
      this.skippedOpportunities = 0;
    } else if (available.length) {
      this.skippedOpportunities += 1;
    }
    if (nextBeat >= beats.length) {
      nextBeat = 0;
      decisionAfter = "restart_fallback";
      edge = { type: "restart_fallback", source: this.current, target: 0, score: 0 };
      this.skippedOpportunities = 0;
    }
    const decision: Decision = {
      step: this.step,
      beat_index: this.current,
      source_start: beat.start,
      source_duration: sourceDuration,
      output_start: this.outputTime,
      decision_after: decisionAfter,
      next_beat: nextBeat,
      branch_probability: probability,
      edge_score: edgeScore,
      edge,
    };
    this.step += 1;
    this.outputTime += sourceDuration;
    this.current = nextBeat;
    return decision;
  }
}

export function makeDecisionSequence(
  analysis: AnalysisArtifact,
  graph: GraphArtifact,
  durationSeconds: number,
  seed: number,
  config: TraversalConfig = { ...defaultTraversalConfig },
): Decision[] {
  const session = new TraversalSession(analysis, graph, seed, config);
  const decisions: Decision[] = [];
  const minimumBeat = Math.max(0.02, Math.min(...analysis.beats.map((beat) => beat.duration)));
  const maximumSteps = Math.max(1000, Math.trunc(durationSeconds / minimumBeat) * 2);
  while (decisions.length < maximumSteps) {
    const decision = session.next(durationSeconds);
    if (!decision) break;
    decisions.push(decision);
  }
  return decisions;
}
