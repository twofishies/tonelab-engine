export const defaultTraversalConfig = {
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
export class PortableRng {
    static generatorName = "tonelab.xorshift32-v1";
    state;
    constructor(seed) {
        this.state = ((Math.trunc(seed) >>> 0) ^ 0x9e3779b9) >>> 0;
        if (this.state === 0)
            this.state = 0x6d2b79f5;
    }
    nextU32() {
        let value = this.state;
        value = (value ^ (value << 13)) >>> 0;
        value = (value ^ (value >>> 17)) >>> 0;
        value = (value ^ (value << 5)) >>> 0;
        this.state = value;
        return value;
    }
    random() {
        return this.nextU32() / 4_294_967_296;
    }
    weightedIndex(weights) {
        const total = weights.reduce((sum, value) => sum + value, 0);
        if (!(total > 0))
            throw new Error("weights must have a positive sum");
        const threshold = this.random() * total;
        let cumulative = 0;
        for (let index = 0; index < weights.length; index += 1) {
            cumulative += weights[index] ?? 0;
            if (threshold < cumulative)
                return index;
        }
        return weights.length - 1;
    }
}
export class TraversalSession {
    analysis;
    config;
    jumps = new Map();
    rng;
    recent = [];
    skippedOpportunities = 0;
    outputTime = 0;
    step = 0;
    current;
    constructor(analysis, graph, seed, config = { ...defaultTraversalConfig }, startBeat = 0) {
        this.analysis = analysis;
        this.config = config;
        this.current = startBeat;
        this.rng = new PortableRng(seed);
        for (const edge of graph.edges) {
            if (edge.type !== "jump")
                continue;
            const list = this.jumps.get(edge.source) ?? [];
            list.push(edge);
            this.jumps.set(edge.source, list);
        }
    }
    updateConfig(config) {
        this.config = config;
        if (this.recent.length > config.recentTargetWindow) {
            this.recent = this.recent.slice(-config.recentTargetWindow);
        }
    }
    next(maximumDuration = Number.POSITIVE_INFINITY) {
        const beats = this.analysis.beats;
        const beat = beats[this.current];
        if (!beat)
            return null;
        const remaining = maximumDuration - this.outputTime;
        const sourceDuration = Math.min(beat.duration, remaining);
        if (!(sourceDuration > 0))
            return null;
        let available = (this.jumps.get(this.current) ?? []).filter((edge) => !this.config.reverseOnly || edge.target < edge.source);
        const fresh = available.filter((edge) => !this.recent.includes(edge.target));
        if (fresh.length)
            available = fresh;
        const endlessAtEnd = this.config.endless && this.current >= beats.length - 1;
        if (endlessAtEnd && !available.length) {
            const lookback = Math.min(this.config.endlessLookbackBeats, this.current + 1);
            const pool = [];
            for (let nearby = this.current; nearby > this.current - lookback; nearby -= 1) {
                for (const edge of this.jumps.get(nearby) ?? []) {
                    if (edge.target < nearby && !this.recent.includes(edge.target))
                        pool.push(edge);
                }
            }
            if (pool.length)
                available = pool;
        }
        const probability = Math.min(this.config.maximumProbability, this.config.baseProbability + this.skippedOpportunities * this.config.probabilityRamp);
        const forced = this.current >= beats.length - 1;
        const takeJump = available.length > 0 && (forced || this.rng.random() < probability);
        let nextBeat = this.current + 1;
        let decisionAfter = "sequential";
        let edgeScore = null;
        let edge = { type: "sequential", source: this.current, target: nextBeat, score: 1 };
        if (takeJump) {
            const spans = available.map((candidate) => Math.abs(candidate.temporal_distance_beats ?? candidate.target - this.current));
            const maximumSpan = Math.max(...spans, 1);
            const branchPref = endlessAtEnd ? this.config.endlessLongBranchPreference : this.config.longBranchPreference;
            const weights = available.map((candidate, index) => Math.max(1e-6, candidate.score)
                * (1 + branchPref * (spans[index] ?? 0) / maximumSpan));
            const chosen = available[this.rng.weightedIndex(weights)];
            if (!chosen)
                throw new Error("weighted edge selection failed");
            edge = { ...chosen };
            nextBeat = chosen.target;
            edgeScore = chosen.score;
            decisionAfter = "jump";
            this.recent.push(nextBeat);
            this.recent = this.recent.slice(-this.config.recentTargetWindow);
            this.skippedOpportunities = 0;
        }
        else if (available.length) {
            this.skippedOpportunities += 1;
        }
        if (nextBeat >= beats.length) {
            nextBeat = 0;
            decisionAfter = "restart_fallback";
            edge = { type: "restart_fallback", source: this.current, target: 0, score: 0 };
            this.skippedOpportunities = 0;
        }
        const decision = {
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
export function makeDecisionSequence(analysis, graph, durationSeconds, seed, config = { ...defaultTraversalConfig }) {
    const session = new TraversalSession(analysis, graph, seed, config);
    const decisions = [];
    const minimumBeat = Math.max(0.02, Math.min(...analysis.beats.map((beat) => beat.duration)));
    const maximumSteps = Math.max(1000, Math.trunc(durationSeconds / minimumBeat) * 2);
    while (decisions.length < maximumSteps) {
        const decision = session.next(durationSeconds);
        if (!decision)
            break;
        decisions.push(decision);
    }
    return decisions;
}
