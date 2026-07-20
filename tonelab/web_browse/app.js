const byId = (id) => {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing element #${id}`);
  return element;
};

const NOTE_NAMES = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"];
const PEAK_BUCKETS = 1200;

let analysis = null;
let currentJobId = null;
let loadGeneration = 0;
let sortKey = "start";
let sortDirection = "asc";
let filterState = {};
let uploadedFile = null;
let playDirection = "forward";

let audioCtx = null;
let audioBuffer = null;
let waveformPeaks = null;
let lastRows = [];
let lastFilteredIndexSet = new Set();

const playback = {
  sources: [],
  sequence: [],
  playing: false,
  rafId: null,
};

const fmt = (value, digits = 2) =>
  typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";

function escapeHtml(value) {
  const span = document.createElement("span");
  span.textContent = value;
  return span.innerHTML;
}

// --- Row model -------------------------------------------------------------
//
// Each row flattens one beat plus everything the analysis exposes about it
// into scalar fields the table/filters can sort and compare directly.

function regionFor(beatIndex) {
  const region = analysis?.beats?.[beatIndex]?.rhythm_region;
  if (region == null) return null;
  return analysis?.rhythm_regions?.find((entry) => entry.index === region) ?? null;
}

function buildRows() {
  if (!analysis) return [];
  const hz = analysis.track?.analysis_sample_rate ?? 22050;
  return analysis.beats.map((beat, index) => {
    const descriptor = beat.descriptor ?? {};
    const pitches = descriptor.pitches ?? [];
    const spectral = descriptor.spectral ?? [];
    const boundary = descriptor.boundary ?? {};
    const entry = boundary.entry ?? {};
    const exit = boundary.exit ?? {};
    const dominantPitch = pitches.length
      ? pitches.reduce((best, value, pitchIndex) => (value > pitches[best] ? pitchIndex : best), 0)
      : null;
    const local = beat.local_meter ?? null;
    const region = regionFor(index);
    return {
      index,
      start: beat.start,
      duration: beat.duration,
      confidence: beat.confidence,
      loudness_db: descriptor.loudness_db ?? null,
      note: dominantPitch != null ? NOTE_NAMES[dominantPitch] : null,
      note_index: dominantPitch,
      chroma_strength: dominantPitch != null ? pitches[dominantPitch] : null,
      spectral_centroid_hz: spectral.length ? spectral[0] * hz : null,
      spectral_bandwidth_hz: spectral.length ? spectral[1] * hz : null,
      spectral_rolloff_hz: spectral.length ? spectral[2] * hz : null,
      spectral_flatness: spectral.length ? spectral[3] : null,
      transient_entry: entry.transient_strength ?? null,
      transient_exit: exit.transient_strength ?? null,
      bar_index: beat.bar_index ?? null,
      beat_in_bar: beat.beat_in_bar ?? null,
      region_classification: region?.classification ?? null,
      region_confidence: region?.confidence ?? null,
      meter_confidence: local?.confidence ?? null,
      cycle_pulses: local?.cycle_pulses ?? null,
      segment_count: Array.isArray(beat.segment_indices) ? beat.segment_indices.length : null,
    };
  });
}

// --- Column model ------------------------------------------------------

const COLUMNS = [
  { key: "index", label: "#", type: "number", digits: 0 },
  { key: "start", label: "Start (s)", type: "number", digits: 3 },
  { key: "duration", label: "Dur (s)", type: "number", digits: 3 },
  { key: "confidence", label: "Confidence", type: "number", digits: 2 },
  { key: "loudness_db", label: "Loudness (dB)", type: "number", digits: 1 },
  { key: "note", label: "Note", type: "category" },
  { key: "chroma_strength", label: "Chroma strength", type: "number", digits: 2 },
  { key: "spectral_centroid_hz", label: "Centroid (Hz)", type: "number", digits: 0 },
  { key: "spectral_bandwidth_hz", label: "Bandwidth (Hz)", type: "number", digits: 0 },
  { key: "spectral_rolloff_hz", label: "Rolloff (Hz)", type: "number", digits: 0 },
  { key: "spectral_flatness", label: "Flatness", type: "number", digits: 3 },
  { key: "transient_entry", label: "Transient in", type: "number", digits: 2 },
  { key: "transient_exit", label: "Transient out", type: "number", digits: 2 },
  { key: "bar_index", label: "Bar", type: "number", digits: 0 },
  { key: "beat_in_bar", label: "Pos in bar", type: "number", digits: 0 },
  { key: "cycle_pulses", label: "Cycle", type: "number", digits: 0 },
  { key: "meter_confidence", label: "Meter conf.", type: "number", digits: 2 },
  { key: "region_classification", label: "Region", type: "category" },
  { key: "segment_count", label: "Segments", type: "number", digits: 0 },
];

const FILTERABLE = new Set([
  "start",
  "confidence",
  "loudness_db",
  "chroma_strength",
  "spectral_centroid_hz",
  "spectral_bandwidth_hz",
  "spectral_rolloff_hz",
  "spectral_flatness",
  "transient_entry",
  "transient_exit",
  "meter_confidence",
]);

function columnFormat(column, value) {
  if (value == null) return "—";
  if (column.type === "number") return fmt(value, column.digits);
  return String(value);
}

// --- Filtering & sorting -----------------------------------------------

function numericBounds(rows, key) {
  const values = rows.map((row) => row[key]).filter((value) => typeof value === "number" && Number.isFinite(value));
  if (!values.length) return null;
  return { min: Math.min(...values), max: Math.max(...values) };
}

function resetFilters(rows) {
  filterState = { notes: new Set(), regions: new Set(), onlyMetered: false };
  for (const key of FILTERABLE) {
    const bounds = numericBounds(rows, key);
    filterState[key] = bounds ? { min: bounds.min, max: bounds.max } : null;
  }
}

function applyFilters(rows) {
  return rows.filter((row) => {
    for (const key of FILTERABLE) {
      const range = filterState[key];
      if (!range || row[key] == null) continue;
      if (row[key] < range.min || row[key] > range.max) return false;
    }
    if (filterState.notes.size && (row.note == null || !filterState.notes.has(row.note))) return false;
    if (filterState.regions.size && (row.region_classification == null || !filterState.regions.has(row.region_classification)))
      return false;
    if (filterState.onlyMetered && row.beat_in_bar == null) return false;
    return true;
  });
}

function sortRows(rows) {
  const direction = sortDirection === "asc" ? 1 : -1;
  return [...rows].sort((left, right) => {
    const a = left[sortKey];
    const b = right[sortKey];
    if (a == null && b == null) return left.index - right.index;
    if (a == null) return 1;
    if (b == null) return -1;
    if (typeof a === "string" || typeof b === "string") return direction * String(a).localeCompare(String(b));
    return direction * (a - b);
  });
}

// --- Rendering -----------------------------------------------------------

function renderFilters(rows) {
  const grid = byId("filter-grid");
  if (!rows.length) {
    grid.innerHTML = '<div class="empty-row">Load a track to filter its beats.</div>';
    return;
  }
  const numericFields = [
    ["start", "Time (s)", 2],
    ["confidence", "Confidence", 2],
    ["loudness_db", "Loudness (dB)", 1],
    ["chroma_strength", "Chroma strength", 2],
    ["spectral_centroid_hz", "Centroid (Hz)", 0],
    ["spectral_bandwidth_hz", "Bandwidth (Hz)", 0],
    ["spectral_rolloff_hz", "Rolloff (Hz)", 0],
    ["spectral_flatness", "Flatness", 3],
    ["transient_entry", "Transient in", 2],
    ["transient_exit", "Transient out", 2],
    ["meter_confidence", "Meter confidence", 2],
  ];
  const pieces = [];
  const boundsByKey = {};
  for (const [key, label, digits] of numericFields) {
    const bounds = numericBounds(rows, key);
    if (!bounds) continue;
    boundsByKey[key] = bounds;
    const current = filterState[key] ?? bounds;
    const span = bounds.max - bounds.min;
    const step = span > 0 ? span / 500 : 1;
    pieces.push(`
      <div class="filter-field" data-key="${key}" data-digits="${digits}">
        <label><span>${escapeHtml(label)}</span><span class="filter-live">${fmt(current.min, digits)} – ${fmt(current.max, digits)}</span></label>
        <div class="range-slider">
          <div class="range-slider-track"></div>
          <input type="range" class="range-min" min="${bounds.min}" max="${bounds.max}" step="${step}" value="${current.min}">
          <input type="range" class="range-max" min="${bounds.min}" max="${bounds.max}" step="${step}" value="${current.max}">
        </div>
      </div>`);
  }
  const notes = [...new Set(rows.map((row) => row.note).filter(Boolean))];
  if (notes.length) {
    pieces.push(`
      <div class="filter-field checks" data-key="notes">
        <label style="width:100%"><span>Dominant note</span></label>
        ${notes
          .map(
            (note) => `<label class="note-toggle"><input type="checkbox" value="${escapeHtml(note)}" ${filterState.notes.has(note) ? "checked" : ""}><span>${escapeHtml(note)}</span></label>`,
          )
          .join("")}
      </div>`);
  }
  const regions = [...new Set(rows.map((row) => row.region_classification).filter(Boolean))];
  if (regions.length) {
    pieces.push(`
      <div class="filter-field checks" data-key="regions">
        <label style="width:100%"><span>Rhythm region</span></label>
        ${regions
          .map(
            (region) => `<label class="note-toggle"><input type="checkbox" value="${escapeHtml(region)}" ${filterState.regions.has(region) ? "checked" : ""}><span>${escapeHtml(region)}</span></label>`,
          )
          .join("")}
        <label class="note-toggle"><input type="checkbox" id="only-metered" ${filterState.onlyMetered ? "checked" : ""}><span>Has bar position</span></label>
      </div>`);
  }
  grid.innerHTML = pieces.join("");

  grid.querySelectorAll(".filter-field[data-key]").forEach((field) => {
    const key = field.getAttribute("data-key");
    if (key === "notes" || key === "regions") {
      field.querySelectorAll('input[type="checkbox"]:not(#only-metered)').forEach((checkbox) => {
        checkbox.addEventListener("change", () => {
          const target = key === "notes" ? filterState.notes : filterState.regions;
          if (checkbox.checked) target.add(checkbox.value);
          else target.delete(checkbox.value);
          renderTable();
        });
      });
      const onlyMetered = field.querySelector("#only-metered");
      onlyMetered?.addEventListener("change", () => {
        filterState.onlyMetered = onlyMetered.checked;
        renderTable();
      });
      return;
    }
    const minInput = field.querySelector(".range-min");
    const maxInput = field.querySelector(".range-max");
    const track = field.querySelector(".range-slider-track");
    const label = field.querySelector(".filter-live");
    const digits = Number(field.getAttribute("data-digits")) || 2;
    const bounds = boundsByKey[key];
    const updateTrack = () => {
      const span = bounds.max - bounds.min || 1;
      const minPct = ((Number(minInput.value) - bounds.min) / span) * 100;
      const maxPct = ((Number(maxInput.value) - bounds.min) / span) * 100;
      track.style.background = `linear-gradient(to right, var(--line) 0%, var(--line) ${minPct}%, var(--amber) ${minPct}%, var(--amber) ${maxPct}%, var(--line) ${maxPct}%, var(--line) 100%)`;
    };
    const applyRange = () => {
      const min = Number(minInput.value);
      const max = Number(maxInput.value);
      filterState[key] = { min, max };
      if (label) label.textContent = `${fmt(min, digits)} – ${fmt(max, digits)}`;
      updateTrack();
      renderTable();
    };
    minInput.addEventListener("input", () => {
      if (Number(minInput.value) > Number(maxInput.value)) minInput.value = maxInput.value;
      applyRange();
    });
    maxInput.addEventListener("input", () => {
      if (Number(maxInput.value) < Number(minInput.value)) maxInput.value = minInput.value;
      applyRange();
    });
    updateTrack();
  });
}

function renderTableHead() {
  const head = byId("beat-table-head");
  head.innerHTML =
    "<tr>" +
    COLUMNS.map((column) => {
      const sorted = column.key === sortKey;
      const arrow = sorted ? `<span class="sort-arrow">${sortDirection === "asc" ? "▲" : "▼"}</span>` : "";
      return `<th data-key="${column.key}" class="${sorted ? "sorted" : ""}">${escapeHtml(column.label)}${arrow}</th>`;
    }).join("") +
    "</tr>";
  head.querySelectorAll("th").forEach((th) => {
    th.addEventListener("click", () => {
      const key = th.getAttribute("data-key");
      if (sortKey === key) {
        sortDirection = sortDirection === "asc" ? "desc" : "asc";
      } else {
        sortKey = key;
        sortDirection = "asc";
      }
      renderTable();
    });
  });
}

function regionBadge(classification) {
  if (!classification) return "—";
  return `<span class="badge badge-${classification}">${escapeHtml(classification)}</span>`;
}

function renderTable() {
  if (!analysis) return;
  const allRows = buildRows();
  const filtered = sortRows(applyFilters(allRows));
  lastRows = allRows;
  lastFilteredIndexSet = new Set(filtered.map((row) => row.index));
  byId("metric-shown").textContent = String(filtered.length);
  byId("table-summary").textContent = `Showing ${filtered.length} of ${allRows.length} beats · click a column to sort`;
  updateSequenceSummary(filtered.length);
  updateTransportButtons();
  drawTimeline(null);
  const body = byId("beat-table-body");
  if (!filtered.length) {
    body.innerHTML = '<tr><td class="empty-row" colspan="' + COLUMNS.length + '">No beats match these filters.</td></tr>';
    return;
  }
  const previewEnabled = byId("preview-audio").checked;
  body.innerHTML = filtered
    .map((row) => {
      const cells = COLUMNS.map((column) => {
        if (column.key === "region_classification") {
          return `<td>${regionBadge(row.region_classification)}</td>`;
        }
        const className = column.type === "number" ? "num" : "";
        const muted = row[column.key] == null ? " muted-cell" : "";
        return `<td class="${className}${muted}">${escapeHtml(columnFormat(column, row[column.key]))}</td>`;
      }).join("");
      return `<tr data-index="${row.index}" class="${previewEnabled ? "clickable" : ""}">${cells}</tr>`;
    })
    .join("");
  if (previewEnabled) {
    body.querySelectorAll("tr[data-index]").forEach((row) => {
      row.addEventListener("click", () => void previewBeat(Number(row.getAttribute("data-index"))));
    });
  }
}

function updateSequenceSummary(shownCount) {
  const el = byId("sequence-summary");
  if (!analysis) {
    el.textContent = "Load a track to build a playable sequence.";
    return;
  }
  if (playback.playing) return;
  const columnLabel = COLUMNS.find((column) => column.key === sortKey)?.label ?? sortKey;
  const dirLabel = playDirection === "reverse" ? "reverse" : "forward";
  el.textContent = `${shownCount} beats queued · sorted by ${columnLabel} (${sortDirection}) · ${dirLabel} playout`;
}

function highlightPlayingRow(index) {
  document.querySelectorAll("#beat-table-body tr.playing").forEach((row) => row.classList.remove("playing"));
  if (index == null) return;
  document.querySelector(`#beat-table-body tr[data-index="${index}"]`)?.classList.add("playing");
}

// --- Audio engine ----------------------------------------------------------

async function ensureAudioContext() {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (audioCtx.state === "suspended") await audioCtx.resume();
  return audioCtx;
}

async function decodeUploadedAudio(file) {
  const ctx = await ensureAudioContext();
  const data = await file.arrayBuffer();
  return ctx.decodeAudioData(data);
}

function computeWaveformPeaks(buffer) {
  const channel = buffer.getChannelData(0);
  const total = channel.length;
  const bucketSize = Math.max(1, Math.floor(total / PEAK_BUCKETS));
  const bucketCount = Math.max(1, Math.floor(total / bucketSize));
  const peaks = new Float32Array(bucketCount * 2);
  for (let i = 0; i < bucketCount; i++) {
    const start = i * bucketSize;
    const end = Math.min(total, start + bucketSize);
    let min = 0;
    let max = 0;
    for (let j = start; j < end; j++) {
      const value = channel[j];
      if (value < min) min = value;
      if (value > max) max = value;
    }
    peaks[i * 2] = min;
    peaks[i * 2 + 1] = max;
  }
  return peaks;
}

function drawTimeline(playheadTime) {
  const canvas = byId("timeline-canvas");
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.floor(rect.width * dpr));
  const height = Math.max(1, Math.floor(120 * dpr));
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, width, height);
  if (!analysis || !waveformPeaks) {
    ctx.fillStyle = "#93a7b4";
    ctx.font = `${12 * dpr}px "Segoe UI", sans-serif`;
    ctx.fillText("Load a track to see its waveform and beats.", 14 * dpr, height / 2);
    return;
  }
  const duration = analysis.track?.duration || 1;
  const mid = height / 2;
  const bucketCount = waveformPeaks.length / 2;
  ctx.strokeStyle = "#29404d";
  ctx.lineWidth = Math.max(1, dpr);
  for (let i = 0; i < bucketCount; i++) {
    const x = (i / bucketCount) * width;
    const min = waveformPeaks[i * 2];
    const max = waveformPeaks[i * 2 + 1];
    ctx.beginPath();
    ctx.moveTo(x, mid + min * mid * 0.9);
    ctx.lineTo(x, mid + max * mid * 0.9);
    ctx.stroke();
  }
  for (const row of lastRows) {
    const included = lastFilteredIndexSet.has(row.index);
    const x = (row.start / duration) * width;
    ctx.strokeStyle = included ? "rgba(240,180,86,0.85)" : "rgba(147,167,180,0.2)";
    ctx.lineWidth = dpr;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  if (playheadTime != null) {
    const x = (playheadTime / duration) * width;
    ctx.strokeStyle = "#6ac4b7";
    ctx.lineWidth = 2 * dpr;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
}

// --- Sequence playback ------------------------------------------------------

function buildSequence() {
  const rows = sortRows(applyFilters(buildRows()));
  return playDirection === "reverse" ? rows.reverse() : rows;
}

function updateTransportButtons() {
  const ready = !!(analysis && audioBuffer);
  byId("play-sequence").disabled = !ready || playback.playing;
  byId("pause-sequence").disabled = !ready || !playback.playing;
  byId("stop-sequence").disabled = !ready || !playback.playing;
  byId("export-sequence").disabled = !ready;
}

async function playSequence() {
  if (!analysis || !audioBuffer) return;
  stopSequence();
  const ctx = await ensureAudioContext();
  const sequence = buildSequence();
  if (!sequence.length) return;
  let cursor = ctx.currentTime + 0.1;
  const scheduled = [];
  for (const row of sequence) {
    const duration = Math.max(0.02, row.duration || 0.02);
    const node = ctx.createBufferSource();
    node.buffer = audioBuffer;
    node.connect(ctx.destination);
    node.start(cursor, row.start, duration);
    scheduled.push({ node, row, scheduledAt: cursor, duration });
    cursor += duration;
  }
  playback.sources = scheduled;
  playback.sequence = sequence;
  playback.playing = true;
  byId("pause-sequence").textContent = "Pause";
  updateTransportButtons();
  const columnLabel = COLUMNS.find((column) => column.key === sortKey)?.label ?? sortKey;
  byId("sequence-summary").textContent =
    `Playing ${sequence.length} beats · sorted by ${columnLabel} (${sortDirection}) · ${playDirection === "reverse" ? "reverse" : "forward"} playout`;
  runPlayheadLoop();
}

async function pauseSequence() {
  if (!audioCtx || !playback.playing) return;
  if (audioCtx.state === "running") {
    await audioCtx.suspend();
    byId("pause-sequence").textContent = "Resume";
  } else if (audioCtx.state === "suspended") {
    await audioCtx.resume();
    byId("pause-sequence").textContent = "Pause";
  }
}

function stopSequence() {
  for (const entry of playback.sources) {
    try {
      entry.node.onended = null;
      entry.node.stop();
    } catch (error) {
      /* already stopped */
    }
    try {
      entry.node.disconnect();
    } catch (error) {
      /* already disconnected */
    }
  }
  playback.sources = [];
  playback.playing = false;
  if (playback.rafId != null) cancelAnimationFrame(playback.rafId);
  playback.rafId = null;
  byId("pause-sequence").textContent = "Pause";
  highlightPlayingRow(null);
  drawTimeline(null);
  updateTransportButtons();
  updateSequenceSummary(lastFilteredIndexSet.size);
}

function runPlayheadLoop() {
  const step = () => {
    if (!playback.playing || !audioCtx) return;
    const sources = playback.sources;
    const last = sources[sources.length - 1];
    const finishedAt = last ? last.scheduledAt + last.duration : 0;
    if (audioCtx.currentTime >= finishedAt) {
      stopSequence();
      return;
    }
    const now = audioCtx.currentTime;
    let current = null;
    for (const entry of sources) {
      if (now >= entry.scheduledAt && now < entry.scheduledAt + entry.duration) {
        current = entry;
        break;
      }
    }
    if (current) {
      drawTimeline(current.row.start + (now - current.scheduledAt));
      highlightPlayingRow(current.row.index);
    }
    playback.rafId = requestAnimationFrame(step);
  };
  playback.rafId = requestAnimationFrame(step);
}

async function previewBeat(index) {
  if (!(analysis && audioBuffer)) return;
  const beat = analysis.beats[index];
  if (!beat) return;
  const ctx = await ensureAudioContext();
  const node = ctx.createBufferSource();
  node.buffer = audioBuffer;
  node.connect(ctx.destination);
  const duration = Math.max(0.02, beat.duration || 0.02);
  node.start(ctx.currentTime, beat.start, duration);
  highlightPlayingRow(index);
  node.onended = () => highlightPlayingRow(null);
}

// --- Export -----------------------------------------------------------

function trimAudioBuffer(buffer, frameCount) {
  if (frameCount >= buffer.length) return buffer;
  const trimmed = new AudioBuffer({
    numberOfChannels: buffer.numberOfChannels,
    length: frameCount,
    sampleRate: buffer.sampleRate,
  });
  for (let channel = 0; channel < buffer.numberOfChannels; channel++) {
    trimmed.copyToChannel(buffer.getChannelData(channel).subarray(0, frameCount), channel);
  }
  return trimmed;
}

function encodeWav(buffer) {
  const numChannels = buffer.numberOfChannels;
  const sampleRate = buffer.sampleRate;
  const numFrames = buffer.length;
  const blockAlign = numChannels * 2;
  const dataSize = numFrames * blockAlign;
  const arrayBuffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(arrayBuffer);
  let offset = 0;
  const writeString = (text) => {
    for (let i = 0; i < text.length; i++) view.setUint8(offset++, text.charCodeAt(i));
  };
  const writeUint32 = (value) => {
    view.setUint32(offset, value, true);
    offset += 4;
  };
  const writeUint16 = (value) => {
    view.setUint16(offset, value, true);
    offset += 2;
  };
  writeString("RIFF");
  writeUint32(36 + dataSize);
  writeString("WAVE");
  writeString("fmt ");
  writeUint32(16);
  writeUint16(1);
  writeUint16(numChannels);
  writeUint32(sampleRate);
  writeUint32(sampleRate * blockAlign);
  writeUint16(blockAlign);
  writeUint16(16);
  writeString("data");
  writeUint32(dataSize);
  const channels = [];
  for (let channel = 0; channel < numChannels; channel++) channels.push(buffer.getChannelData(channel));
  for (let frame = 0; frame < numFrames; frame++) {
    for (let channel = 0; channel < numChannels; channel++) {
      const sample = Math.max(-1, Math.min(1, channels[channel][frame]));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
      offset += 2;
    }
  }
  return arrayBuffer;
}

function safeFileStem(name) {
  return (name || "track").replace(/\.[^./\\]+$/, "").replace(/[^a-z0-9-_]+/gi, "-");
}

async function exportSequence() {
  if (!analysis || !audioBuffer) return;
  const sequence = buildSequence();
  if (!sequence.length) return;
  const button = byId("export-sequence");
  const originalLabel = button.textContent;
  button.disabled = true;
  button.textContent = "Rendering…";
  try {
    const sampleRate = audioBuffer.sampleRate;
    const numChannels = audioBuffer.numberOfChannels;
    const totalDuration = sequence.reduce((sum, row) => sum + Math.max(0.02, row.duration || 0.02), 0);
    const offlineCtx = new OfflineAudioContext(numChannels, Math.ceil(totalDuration * sampleRate) + sampleRate, sampleRate);
    let cursor = 0;
    for (const row of sequence) {
      const duration = Math.max(0.02, row.duration || 0.02);
      const node = offlineCtx.createBufferSource();
      node.buffer = audioBuffer;
      node.connect(offlineCtx.destination);
      node.start(cursor, row.start, duration);
      cursor += duration;
    }
    const rendered = await offlineCtx.startRendering();
    const trimmed = trimAudioBuffer(rendered, Math.round(cursor * sampleRate));
    const wav = encodeWav(trimmed);
    const blob = new Blob([wav], { type: "audio/wav" });
    const url = URL.createObjectURL(blob);
    const stem = safeFileStem(analysis.track?.filename);
    const columnLabel = COLUMNS.find((column) => column.key === sortKey)?.label ?? sortKey;
    const link = document.createElement("a");
    link.href = url;
    link.download = `${stem}-${safeFileStem(columnLabel)}-${sortDirection}-${playDirection}.wav`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 4000);
  } catch (error) {
    console.error("Export failed", error);
    window.alert(`Could not export the current selection: ${error instanceof Error ? error.message : String(error)}`);
  } finally {
    button.disabled = !(analysis && audioBuffer);
    button.textContent = originalLabel;
  }
}

function updateSummary() {
  const track = analysis?.track;
  byId("metric-beats").textContent = analysis ? String(analysis.beats.length) : "—";
  byId("metric-tempo").textContent = track ? `${fmt(track.tempo, 1)} BPM` : "—";
  byId("metric-regions").textContent = analysis?.rhythm_regions ? String(analysis.rhythm_regions.length) : "—";
  byId("track-title").textContent = track?.filename ?? "Choose a song to begin";
  byId("track-subtitle").textContent = analysis
    ? `${fmt(track?.duration, 1)} seconds · ${analysis.beats.length} beats ready to sort and filter`
    : "Every beat becomes one sortable, filterable row: loudness, dominant note, transients, spectral shape, and rhythm position.";
  const warnings = analysis?.warnings ?? [];
  byId("warning-count").textContent = String(warnings.length);
  byId("warning-list").innerHTML = warnings.length
    ? warnings.map((warning) => `<li>${escapeHtml(warning)}</li>`).join("")
    : "<li>No track notes.</li>";
}

function setAnalysisProgress(title, detail, value, state) {
  byId("analysis-progress").textContent = title;
  byId("analysis-detail").textContent = detail;
  byId("analysis-meter").value = value;
  byId("analysis-state").dataset.state = state;
}

async function loadAudioFile(file) {
  const generation = ++loadGeneration;
  stopSequence();
  analysis = null;
  currentJobId = null;
  audioBuffer = null;
  waveformPeaks = null;
  uploadedFile = { file };
  updateSummary();
  renderTableHead();
  renderFilters([]);
  renderTable();
  setAnalysisProgress("Uploading", "Sending your track to the local analysis service.", 0.05, "working");

  const decodePromise = decodeUploadedAudio(file)
    .then((buffer) => {
      if (generation !== loadGeneration) return;
      audioBuffer = buffer;
      waveformPeaks = computeWaveformPeaks(buffer);
      drawTimeline(null);
      updateTransportButtons();
    })
    .catch((error) => {
      console.warn("Could not decode audio for playback", error);
    });

  try {
    const health = await fetch("/api/health");
    if (!health.ok || !health.headers.get("Content-Type")?.includes("application/json")) {
      throw new Error("ToneLab browse service is unavailable; restart tonelab browse");
    }
    const response = await fetch(`/api/jobs?filename=${encodeURIComponent(file.name)}`, {
      method: "POST",
      headers: { "Content-Type": file.type || "application/octet-stream" },
      body: file,
    });
    if (response.status !== 202) {
      const body = await response.json().catch(() => ({}));
      throw new Error(body.error ?? `upload failed with ${response.status}`);
    }
    const { job_id } = await response.json();
    currentJobId = job_id;
    setAnalysisProgress("Analyzing", "Finding beats and musical descriptors.", 0.3, "working");
    const job = await waitForAnalysis(job_id, generation);
    if (generation !== loadGeneration) return;
    analysis = job.result.analysis;
    await decodePromise;
    if (generation !== loadGeneration) return;
    setAnalysisProgress("Ready", `${analysis.beats.length} beats loaded.`, 1, "ready");
    resetFilters(buildRows());
    updateSummary();
    renderTableHead();
    renderFilters(buildRows());
    renderTable();
  } catch (error) {
    if (generation !== loadGeneration) return;
    setAnalysisProgress("Could not analyze this file", error instanceof Error ? error.message : String(error), 1, "error");
  }
}

async function waitForAnalysis(jobId, generation) {
  while (generation === loadGeneration) {
    const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
    if (!response.ok) throw new Error(`analysis status failed with ${response.status}`);
    const job = await response.json();
    if (job.status === "complete") return job;
    if (job.status === "error") throw new Error(job.error ?? job.message);
    await new Promise((resolve) => window.setTimeout(resolve, 350));
  }
  throw new Error("superseded by a newer audio file");
}

byId("audio-file").addEventListener("change", (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  void loadAudioFile(file);
});

byId("preview-audio").addEventListener("change", () => renderTable());

byId("reset-filters").addEventListener("click", () => {
  if (!analysis) return;
  resetFilters(buildRows());
  renderFilters(buildRows());
  renderTable();
});

byId("direction-toggle").addEventListener("click", () => {
  playDirection = playDirection === "forward" ? "reverse" : "forward";
  const button = byId("direction-toggle");
  button.dataset.direction = playDirection;
  button.textContent = playDirection === "forward" ? "▶ Forward" : "◀ Reverse";
  updateSequenceSummary(lastFilteredIndexSet.size);
  if (playback.playing) void playSequence();
});

byId("play-sequence").addEventListener("click", () => void playSequence());
byId("pause-sequence").addEventListener("click", () => void pauseSequence());
byId("stop-sequence").addEventListener("click", () => stopSequence());
byId("export-sequence").addEventListener("click", () => void exportSequence());

byId("timeline-canvas").addEventListener("click", (event) => {
  if (!analysis || !lastRows.length) return;
  const rect = event.currentTarget.getBoundingClientRect();
  const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
  const duration = analysis.track?.duration || 1;
  const time = ratio * duration;
  let closest = lastRows[0];
  let bestDiff = Infinity;
  for (const row of lastRows) {
    const diff = Math.abs(row.start - time);
    if (diff < bestDiff) {
      bestDiff = diff;
      closest = row;
    }
  }
  void previewBeat(closest.index);
});

window.addEventListener("resize", () => drawTimeline(null));

renderTableHead();
updateSummary();
drawTimeline(null);
