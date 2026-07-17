import { TraversalSession, defaultTraversalConfig, } from "./traversal.js";
const byId = (id) => {
    const element = document.getElementById(id);
    if (!element)
        throw new Error(`Missing element #${id}`);
    return element;
};
const audioInput = byId("audio-file");
const canvas = byId("timeline");
const canvasContext = canvas.getContext("2d");
if (!canvasContext)
    throw new Error("Canvas 2D is unavailable");
const ctx = canvasContext;
let analysis = null;
let graph = null;
let audioBuffer = null;
let waveform = null;
let selectedBeat = 0;
let currentBeat = null;
let currentJobId = null;
let player = null;
let loadGeneration = 0;
const fmt = (value, digits = 2) => typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";
function validateAnalysis(value) {
    const errors = [];
    if (value.artifact_type !== "analysis")
        errors.push("artifact_type must be analysis");
    if (!Array.isArray(value.beats) || !value.beats.length)
        errors.push("beats must be non-empty");
    if (!value.track || typeof value.track.duration !== "number")
        errors.push("track duration is missing");
    return errors;
}
function validateGraph(value) {
    const errors = [];
    if (value.artifact_type !== "graph")
        errors.push("artifact_type must be graph");
    if (!Array.isArray(value.edges))
        errors.push("edges must be an array");
    if (analysis && value.analysis_artifact_id !== analysis.artifact_id)
        errors.push("analysis artifact ID does not match");
    if (analysis && value.beat_count !== analysis.beats.length)
        errors.push("beat count does not match analysis");
    return errors;
}
function updateSummary() {
    const track = analysis?.track;
    const jumps = graph?.edges.filter((edge) => edge.type === "jump") ?? [];
    byId("metric-beats").textContent = analysis ? String(analysis.beats.length) : "—";
    byId("metric-tempo").textContent = track ? `${fmt(track.tempo, 1)} BPM` : "—";
    byId("metric-meter").textContent = track ? `${track.meter ?? "—"} beats` : "—";
    byId("metric-branches").textContent = graph ? String(jumps.length) : "—";
    byId("track-title").textContent = track?.filename ?? "Choose a song to begin";
    byId("track-subtitle").textContent = analysis
        ? `${fmt(track?.duration, 1)} seconds · ready to explore and play`
        : "ToneLab will find the rhythm and build the jump map automatically.";
    const threshold = graph?.parameters?.threshold;
    const density = graph?.statistics?.average_branches_per_beat;
    byId("graph-summary").textContent = graph
        ? `${fmt(density, 2)} jump choices per beat · sensitivity ${fmt(threshold, 4)}`
        : "The cut map appears here when your song is ready.";
    const warnings = [...(analysis?.warnings ?? []), ...(graph?.warnings ?? [])];
    byId("warning-count").textContent = String(warnings.length);
    byId("warning-list").innerHTML = warnings.length
        ? warnings.map((warning) => `<li>${escapeHtml(warning)}</li>`).join("")
        : "<li>No track notes.</li>";
    updateInspector();
    drawTimeline();
    updatePlayAvailability();
}
function escapeHtml(value) {
    const span = document.createElement("span");
    span.textContent = value;
    return span.innerHTML;
}
function candidateEdges() {
    if (!graph)
        return [];
    return graph.edges
        .filter((edge) => edge.type === "jump" && edge.source === selectedBeat)
        .sort((left, right) => right.score - left.score);
}
function updateInspector() {
    const beat = analysis?.beats[selectedBeat];
    byId("selected-beat").textContent = beat ? `Beat ${selectedBeat}` : "No beat selected";
    byId("selected-meta").textContent = beat
        ? `${fmt(beat.start, 3)}s · ${fmt(beat.duration, 3)}s · bar ${beat.bar_index ?? "—"}, position ${beat.beat_in_bar ?? "—"}`
        : "Click the timeline after choosing a song.";
    const descriptor = beat?.descriptor;
    const pitches = descriptor?.pitches;
    const pitchNames = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
    const dominant = pitches
        ? pitches.map((value, index) => ({ value, name: pitchNames[index] ?? String(index) }))
            .sort((left, right) => right.value - left.value).slice(0, 3).map((item) => item.name).join(" · ")
        : "—";
    byId("descriptor-summary").innerHTML = descriptor ? [
        ["Loudness", `${fmt(descriptor.loudness_db, 1)} dB`],
        ["Dominant chroma", dominant],
        ["Entry transient", fmt(descriptor.boundary?.entry?.transient_strength, 3)],
        ["Exit transient", fmt(descriptor.boundary?.exit?.transient_strength, 3)],
    ].map(([label, value]) => `<div><small>${label}</small><strong>${value}</strong></div>`).join("")
        : "<div><small>Descriptor</small><strong>Not loaded</strong></div>";
    const edges = candidateEdges();
    const list = byId("candidate-list");
    if (!edges.length) {
        list.innerHTML = "<div class=\"empty-row\">No jump candidates from this beat.</div>";
        return;
    }
    list.innerHTML = edges.map((edge, index) => {
        const boundary = edge.components?.boundary;
        const whole = edge.components?.whole;
        return `<div class="candidate">
      <span class="rank">${index + 1}</span>
      <span><strong>Target ${edge.target}</strong><small>replaces beat ${edge.matched_source ?? edge.source} · ${edge.temporal_distance_beats ?? edge.target - edge.source} beats</small></span>
      <span class="score">${fmt(edge.score, 3)}<small>score</small></span>
      <span class="component">${fmt(boundary, 3)}<small>boundary</small></span>
      <span class="component">${fmt(whole, 3)}<small>whole</small></span>
      <button class="audition" data-source="${edge.source}" data-target="${edge.target}" ${audioBuffer ? "" : "disabled"}>Hear cut</button>
    </div>`;
    }).join("");
    list.querySelectorAll(".audition").forEach((button) => {
        button.addEventListener("click", () => {
            void auditionJump(Number(button.dataset.source), Number(button.dataset.target));
        });
    });
}
async function auditionJump(sourceIndex, targetIndex) {
    if (!(analysis && audioBuffer))
        return;
    player?.stop();
    player = null;
    const sourceBeat = analysis.beats[sourceIndex];
    const targetBeat = analysis.beats[targetIndex];
    if (!(sourceBeat && targetBeat))
        return;
    const context = audioContext();
    byId("scheduler-status").textContent = `Preparing audition ${sourceIndex} → ${targetIndex}…`;
    if (!(await resumeAudio(context)))
        return;
    const start = context.currentTime + 0.06;
    const overlap = Math.min(0.012, sourceBeat.duration * 0.2, targetBeat.duration * 0.2);
    const schedule = (beatStart, duration, at, fadeIn, fadeOut) => {
        const node = context.createBufferSource();
        const gain = context.createGain();
        node.buffer = audioBuffer;
        node.connect(gain).connect(context.destination);
        gain.gain.setValueAtTime(fadeIn ? 0 : 1, at);
        if (fadeIn)
            gain.gain.linearRampToValueAtTime(1, at + overlap);
        if (fadeOut) {
            gain.gain.setValueAtTime(1, at + duration - overlap);
            gain.gain.linearRampToValueAtTime(0, at + duration);
        }
        node.start(at, beatStart, duration);
    };
    schedule(sourceBeat.start, sourceBeat.duration, start, false, true);
    schedule(targetBeat.start, targetBeat.duration, start + sourceBeat.duration - overlap, true, false);
    byId("scheduler-status").textContent = `Auditioning ${sourceIndex} → ${targetIndex}`;
}
async function resumeAudio(context) {
    await Promise.race([
        context.resume(),
        new Promise((resolve) => window.setTimeout(resolve, 1200)),
    ]);
    if (context.state !== "running") {
        byId("scheduler-status").textContent = "Audio output is suspended · activate this tab and press Play again";
        return false;
    }
    return true;
}
function resizeCanvas() {
    const rect = canvas.getBoundingClientRect();
    const scale = Math.max(1, window.devicePixelRatio || 1);
    canvas.width = Math.max(1, Math.round(rect.width * scale));
    canvas.height = Math.max(1, Math.round(rect.height * scale));
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    drawTimeline();
}
function drawTimeline() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#0d1720";
    ctx.fillRect(0, 0, width, height);
    const duration = analysis?.track?.duration ?? audioBuffer?.duration ?? 1;
    const xAt = (time) => (time / duration) * width;
    if (analysis?.sections) {
        analysis.sections.forEach((section, index) => {
            ctx.fillStyle = index % 2 ? "rgba(42, 179, 158, 0.045)" : "rgba(235, 172, 73, 0.035)";
            ctx.fillRect(xAt(section.start), 0, xAt(section.duration), height);
        });
    }
    ctx.strokeStyle = "rgba(164, 184, 197, 0.16)";
    ctx.beginPath();
    ctx.moveTo(0, height * 0.57);
    ctx.lineTo(width, height * 0.57);
    ctx.stroke();
    const peaks = waveform;
    if (peaks?.length) {
        ctx.fillStyle = "rgba(106, 196, 183, 0.52)";
        ctx.beginPath();
        ctx.moveTo(0, height * 0.57);
        peaks.forEach((peak, index) => {
            const x = (index / (peaks.length - 1)) * width;
            ctx.lineTo(x, height * 0.57 - peak * height * 0.28);
        });
        for (let index = peaks.length - 1; index >= 0; index -= 1) {
            const x = (index / (peaks.length - 1)) * width;
            ctx.lineTo(x, height * 0.57 + (peaks[index] ?? 0) * height * 0.28);
        }
        ctx.closePath();
        ctx.fill();
    }
    if (analysis) {
        for (const beat of analysis.beats) {
            const x = xAt(beat.start);
            const downbeat = beat.beat_in_bar === 0;
            ctx.strokeStyle = downbeat ? "rgba(235, 172, 73, 0.50)" : "rgba(164, 184, 197, 0.15)";
            ctx.lineWidth = downbeat ? 1.25 : 0.6;
            ctx.beginPath();
            ctx.moveTo(x, height * 0.46);
            ctx.lineTo(x, height * 0.77);
            ctx.stroke();
        }
        const sourceX = xAt(analysis.beats[selectedBeat]?.start ?? 0);
        for (const edge of candidateEdges()) {
            const targetX = xAt(analysis.beats[edge.target]?.start ?? 0);
            const arcHeight = Math.min(height * 0.36, 26 + Math.abs(targetX - sourceX) * 0.22);
            ctx.strokeStyle = `rgba(235, 172, 73, ${0.28 + edge.score * 0.6})`;
            ctx.lineWidth = 1 + edge.score * 1.4;
            ctx.beginPath();
            ctx.moveTo(sourceX, height * 0.45);
            ctx.quadraticCurveTo((sourceX + targetX) / 2, height * 0.45 - arcHeight, targetX, height * 0.45);
            ctx.stroke();
        }
        drawMarker(sourceX, "#f0b456", height);
        if (currentBeat !== null) {
            drawMarker(xAt(analysis.beats[currentBeat]?.start ?? 0), "#6ac4b7", height, 4);
        }
    }
    ctx.fillStyle = "#93a7b4";
    ctx.font = "12px 'Segoe UI Variable', sans-serif";
    ctx.fillText("0:00", 10, height - 12);
    const mins = Math.floor(duration / 60);
    const secs = Math.floor(duration % 60).toString().padStart(2, "0");
    const label = `${mins}:${secs}`;
    ctx.fillText(label, width - ctx.measureText(label).width - 10, height - 12);
}
function drawMarker(x, color, height, width = 3) {
    ctx.fillStyle = color;
    ctx.fillRect(x - width / 2, height * 0.39, width, height * 0.43);
}
canvas.addEventListener("click", (event) => {
    if (!analysis)
        return;
    const rect = canvas.getBoundingClientRect();
    const time = ((event.clientX - rect.left) / rect.width) * (analysis.track?.duration ?? 0);
    selectedBeat = analysis.beats.reduce((best, beat) => Math.abs(beat.start - time) < Math.abs((analysis?.beats[best]?.start ?? 0) - time) ? beat.index : best, 0);
    updateInspector();
    drawTimeline();
});
audioInput.addEventListener("change", () => {
    const file = audioInput.files?.[0];
    if (!file)
        return;
    void loadAudioFile(file);
});
async function loadAudioFile(file) {
    const generation = ++loadGeneration;
    player?.stop();
    player = null;
    analysis = null;
    graph = null;
    currentJobId = null;
    audioBuffer = null;
    waveform = null;
    selectedBeat = 0;
    updateSummary();
    byId("track-title").textContent = file.name;
    byId("track-subtitle").textContent = "Preparing your track…";
    setAnalysisProgress("Loading audio", "Everything stays on this computer.", 0.03, "working");
    const decodedAudio = audioContext().decodeAudioData(await file.arrayBuffer()).catch((error) => {
        console.warn("Browser audio decode unavailable", error);
        return null;
    });
    try {
        const health = await fetch("/api/health");
        if (!health.ok || !health.headers.get("Content-Type")?.includes("application/json")) {
            throw new Error("ToneLab analysis service is unavailable; restart tonelab serve");
        }
        const response = await fetch(`/api/jobs?filename=${encodeURIComponent(file.name)}`, {
            method: "POST",
            headers: {
                "Content-Type": file.type || "application/octet-stream",
                "X-Filename": encodeURIComponent(file.name),
            },
            body: file,
        });
        if (!response.ok)
            throw new Error(`analysis request failed with ${response.status}`);
        const created = await response.json();
        if (!created.job_id)
            throw new Error("analysis request did not return a job ID");
        currentJobId = created.job_id;
        const completed = await waitForAnalysis(created.job_id, generation);
        if (generation !== loadGeneration)
            return;
        if (!completed.result)
            throw new Error("analysis result is missing");
        const nextAnalysis = completed.result.analysis;
        const analysisErrors = validateAnalysis(nextAnalysis);
        if (analysisErrors.length)
            throw new Error(analysisErrors.join("; "));
        analysis = nextAnalysis;
        const nextGraph = completed.result.graph;
        const graphErrors = validateGraph(nextGraph);
        if (graphErrors.length)
            throw new Error(graphErrors.join("; "));
        graph = nextGraph;
        audioBuffer = await decodedAudio;
        waveform = audioBuffer ? extractWaveform(audioBuffer, 1800) : null;
        setAnalysisProgress(audioBuffer ? "Ready to remix" : "Jump map ready", audioBuffer ? "Press Play or click the map to explore." : "This browser cannot play the file, but its jump map is available.", 1, "ready");
        updateSummary();
    }
    catch (error) {
        if (generation !== loadGeneration)
            return;
        console.error("ToneLab background analysis failed", error);
        analysis = null;
        graph = null;
        audioBuffer = await decodedAudio;
        waveform = audioBuffer ? extractWaveform(audioBuffer, 1800) : null;
        setAnalysisProgress("We couldn’t prepare this track", "Try another MP3, WAV, FLAC or OGG file.", 1, "error");
        updatePlayAvailability();
        drawTimeline();
    }
}
async function waitForAnalysis(jobId, generation) {
    while (generation === loadGeneration) {
        const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
        if (!response.ok)
            throw new Error(`analysis status failed with ${response.status}`);
        const job = await response.json();
        setAnalysisProgress(job.message, friendlyJobDetail(job.status), job.progress, job.status === "error" ? "error" : "working");
        if (job.status === "complete")
            return job;
        if (job.status === "error")
            throw new Error(job.error ?? job.message);
        await new Promise((resolve) => window.setTimeout(resolve, 450));
    }
    throw new Error("superseded by a newer audio file");
}
function friendlyJobDetail(status) {
    if (status === "queued")
        return "Your track is next in line.";
    if (status === "analyzing")
        return "Listening for beats, bars and musical character.";
    if (status === "building_graph")
        return "Comparing possible cuts for smooth transitions.";
    if (status === "complete")
        return "Press Play or click the map to explore.";
    return "Try another common audio format.";
}
function setAnalysisProgress(title, detail, progress, state) {
    byId("analysis-progress").textContent = title;
    byId("analysis-detail").textContent = detail;
    const meter = byId("analysis-meter");
    meter.value = Math.max(0, Math.min(1, progress));
    byId("analysis-state").dataset.state = state;
}
function extractWaveform(buffer, points) {
    const channel = buffer.getChannelData(0);
    const peaks = new Float32Array(points);
    const stride = Math.max(1, Math.floor(channel.length / points));
    for (let point = 0; point < points; point += 1) {
        let peak = 0;
        const end = Math.min(channel.length, (point + 1) * stride);
        for (let index = point * stride; index < end; index += 1)
            peak = Math.max(peak, Math.abs(channel[index] ?? 0));
        peaks[point] = peak;
    }
    return peaks;
}
let sharedAudioContext = null;
function audioContext() {
    sharedAudioContext ??= new AudioContext({ latencyHint: "interactive" });
    return sharedAudioContext;
}
function traversalConfig() {
    return {
        baseProbability: Number(byId("base-probability").value),
        probabilityRamp: Number(byId("probability-ramp").value),
        maximumProbability: Number(byId("maximum-probability").value),
        recentTargetWindow: Number(byId("recent-window").value),
        longBranchPreference: Number(byId("long-preference").value),
        reverseOnly: byId("reverse-only").checked,
        endless: byId("endless").checked,
    };
}
document.querySelectorAll("input[type=range]").forEach((input) => {
    const output = document.querySelector(`output[for="${input.id}"]`);
    const refresh = () => {
        if (output)
            output.value = input.id === "recent-window" ? input.value : Number(input.value).toFixed(2);
        player?.updateConfig(traversalConfig());
    };
    input.addEventListener("input", refresh);
    refresh();
});
byId("reverse-only").addEventListener("change", () => player?.updateConfig(traversalConfig()));
byId("endless").addEventListener("change", () => player?.updateConfig(traversalConfig()));
byId("meter-alignment").addEventListener("change", () => {
    void rebuildGraphForMeterPreference();
});
async function rebuildGraphForMeterPreference() {
    if (!(currentJobId && analysis))
        return;
    const generation = loadGeneration;
    player?.stop();
    player = null;
    updatePlayAvailability();
    const strength = Number(byId("meter-alignment").value);
    setAnalysisProgress("Updating jump map", "Applying your beat-in-bar preference.", 0.7, "working");
    try {
        const response = await fetch(`/api/jobs/${encodeURIComponent(currentJobId)}/graph?meter_alignment_strength=${encodeURIComponent(String(strength))}`, { method: "POST" });
        if (!response.ok)
            throw new Error(`graph update failed with ${response.status}`);
        const completed = await waitForAnalysis(currentJobId, generation);
        if (generation !== loadGeneration || !completed.result)
            return;
        const nextGraph = completed.result.graph;
        const errors = validateGraph(nextGraph);
        if (errors.length)
            throw new Error(errors.join("; "));
        graph = nextGraph;
        setAnalysisProgress("Ready to remix", "The jump map now uses your beat-in-bar preference.", 1, "ready");
        updateSummary();
        updateInspector();
        drawTimeline();
    }
    catch (error) {
        console.error("ToneLab graph rebuild failed", error);
        setAnalysisProgress("Couldn’t update the jump map", "Your existing analysis is still available.", 1, "error");
    }
    finally {
        updatePlayAvailability();
    }
}
function updatePlayAvailability() {
    const disabled = !(analysis && graph && audioBuffer);
    byId("play-button").disabled = disabled;
    byId("restart-button").disabled = disabled;
}
byId("demo-button").addEventListener("click", () => {
    void loadAudioFile(createSyntheticDemoFile());
});
function createSyntheticDemoFile() {
    const sampleRate = 22_050;
    const duration = 12;
    const sampleCount = sampleRate * duration;
    const pcm = new Float32Array(sampleCount);
    const chordRoots = [110, 146.83, 164.81, 130.81];
    for (let index = 0; index < sampleCount; index += 1) {
        const time = index / sampleRate;
        const beatPhase = time % 0.5;
        const halfBeatPhase = time % 0.25;
        const root = chordRoots[Math.floor(time / 2) % chordRoots.length] ?? 110;
        const kick = Math.sin(2 * Math.PI * (58 - beatPhase * 45) * time) * Math.exp(-beatPhase * 24) * 0.45;
        const tick = Math.sin(2 * Math.PI * 3400 * time) * Math.exp(-halfBeatPhase * 65) * 0.09;
        const chord = (Math.sin(2 * Math.PI * root * time)
            + 0.55 * Math.sin(2 * Math.PI * root * 1.25 * time)
            + 0.42 * Math.sin(2 * Math.PI * root * 1.5 * time)) * 0.08;
        pcm[index] = Math.max(-1, Math.min(1, kick + tick + chord));
    }
    const bytes = new ArrayBuffer(44 + sampleCount * 2);
    const view = new DataView(bytes);
    const writeText = (offset, value) => {
        for (let index = 0; index < value.length; index += 1)
            view.setUint8(offset + index, value.charCodeAt(index));
    };
    writeText(0, "RIFF");
    view.setUint32(4, 36 + sampleCount * 2, true);
    writeText(8, "WAVE");
    writeText(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeText(36, "data");
    view.setUint32(40, sampleCount * 2, true);
    for (let index = 0; index < sampleCount; index += 1) {
        view.setInt16(44 + index * 2, Math.round((pcm[index] ?? 0) * 32767), true);
    }
    return new File([bytes], "Synthetic jump-check loop.wav", { type: "audio/wav" });
}
byId("play-button").addEventListener("click", async () => {
    if (!(analysis && graph && audioBuffer))
        return;
    if (!player)
        player = new LivePlayer(audioContext(), audioBuffer, analysis, graph);
    if (player.isPlaying) {
        await player.pause();
    }
    else {
        await player.play(selectedBeat);
    }
});
byId("restart-button").addEventListener("click", async () => {
    if (!(analysis && graph && audioBuffer))
        return;
    player?.stop();
    player = new LivePlayer(audioContext(), audioBuffer, analysis, graph);
    await player.play(selectedBeat);
});
class LivePlayer {
    context;
    buffer;
    analysisValue;
    graphValue;
    isPlaying = false;
    session = null;
    timer = null;
    underruns = 0;
    scheduled = [];
    nextTime = 0;
    constructor(context, buffer, analysisValue, graphValue) {
        this.context = context;
        this.buffer = buffer;
        this.analysisValue = analysisValue;
        this.graphValue = graphValue;
    }
    updateConfig(config) {
        this.session?.updateConfig(config);
    }
    async play(startBeat) {
        if (this.context.state === "suspended" && this.session) {
            byId("scheduler-status").textContent = "Requesting audio output…";
            if (!(await resumeAudio(this.context)))
                return;
            this.isPlaying = true;
            this.updateButton();
            return;
        }
        this.stop();
        byId("scheduler-status").textContent = "Requesting audio output…";
        if (!(await resumeAudio(this.context)))
            return;
        this.session = new TraversalSession(this.analysisValue, this.graphValue, Number(byId("seed").value), traversalConfig(), startBeat);
        this.nextTime = this.context.currentTime + 0.08;
        this.underruns = 0;
        byId("scheduler-status").textContent = "Scheduler ready · 750 ms lookahead";
        this.isPlaying = true;
        this.schedule();
        this.timer = window.setInterval(() => this.schedule(), 50);
        requestAnimationFrame(() => this.animate());
        this.updateButton();
    }
    async pause() {
        await this.context.suspend();
        this.isPlaying = false;
        this.updateButton();
    }
    stop() {
        if (this.timer !== null)
            window.clearInterval(this.timer);
        this.timer = null;
        for (const item of this.scheduled) {
            try {
                item.source.stop();
            }
            catch { }
        }
        this.scheduled = [];
        this.session = null;
        this.isPlaying = false;
        currentBeat = null;
        this.updateButton();
        drawTimeline();
    }
    nextDecision() {
        return this.session?.next() ?? null;
    }
    schedule() {
        if (!this.isPlaying)
            return;
        if (this.nextTime < this.context.currentTime + 0.02) {
            const lateness = Math.max(0, this.context.currentTime - this.nextTime);
            this.underruns += 1;
            this.nextTime = this.context.currentTime + 0.03;
            byId("scheduler-status").textContent = `${this.underruns} late scheduling event${this.underruns === 1 ? "" : "s"}`;
            console.warn("ToneLab scheduler late decision", { latenessSeconds: lateness, count: this.underruns });
        }
        const horizon = this.context.currentTime + 0.75;
        while (this.nextTime < horizon) {
            const decision = this.nextDecision();
            if (!decision) {
                this.stop();
                return;
            }
            const duration = Math.min(decision.source_duration, Math.max(0, this.buffer.duration - decision.source_start));
            if (!(duration > 0)) {
                this.stop();
                return;
            }
            const nextDuration = this.analysisValue.beats[decision.next_beat]?.duration ?? duration;
            const discontinuity = decision.decision_after !== "sequential";
            const overlap = discontinuity ? Math.min(0.012, duration * 0.2, nextDuration * 0.2) : 0;
            const source = this.context.createBufferSource();
            const gain = this.context.createGain();
            source.buffer = this.buffer;
            source.connect(gain).connect(this.context.destination);
            gain.gain.setValueAtTime(1, this.nextTime);
            if (overlap > 0) {
                gain.gain.setValueAtTime(1, this.nextTime + duration - overlap);
                gain.gain.linearRampToValueAtTime(0, this.nextTime + duration);
            }
            const previous = this.scheduled.at(-1);
            const incomingOverlap = previous ? Math.max(0, previous.end - this.nextTime) : 0;
            if (incomingOverlap > 0) {
                gain.gain.setValueAtTime(0, this.nextTime);
                gain.gain.linearRampToValueAtTime(1, this.nextTime + incomingOverlap);
            }
            source.start(this.nextTime, decision.source_start, duration);
            this.scheduled.push({ source, start: this.nextTime, end: this.nextTime + duration, beat: decision.beat_index });
            this.nextTime += duration - overlap;
        }
        this.scheduled = this.scheduled.filter((item) => item.end > this.context.currentTime - 0.1);
    }
    animate() {
        if (!this.isPlaying)
            return;
        const now = this.context.currentTime;
        const active = [...this.scheduled].reverse().find((item) => item.start <= now && item.end > now);
        if (active && currentBeat !== active.beat) {
            currentBeat = active.beat;
            byId("now-playing").textContent = `Beat ${active.beat}`;
            drawTimeline();
        }
        requestAnimationFrame(() => this.animate());
    }
    updateButton() {
        byId("play-label").textContent = this.isPlaying ? "Pause" : "Play";
        byId("play-icon").textContent = this.isPlaying ? "Ⅱ" : "▶";
    }
}
new ResizeObserver(resizeCanvas).observe(canvas);
Object.assign(defaultTraversalConfig, traversalConfig());
updateSummary();
