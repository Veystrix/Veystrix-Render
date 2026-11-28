/* Veystrix-Render Studio Frontend (Canvas, Node Pipeline, Compare A/B, Queue, Gallery) */

const PRESET_PROMPTS = {
  editorial:
    "An editorial medium-format portrait of a ceramicist in a sunlit Kyoto workshop, wearing a linen apron dusted with clay, warm directional window light catching fine dust motes, shallow 85mm depth of field, Kodak Portra 400 grain, crisp skin texture, calm natural expression.",
  cyberpunk:
    "Rain-slicked back alley in Shinjuku at midnight, glowing kanji neon signs reflecting across wet asphalt puddles, steam rising from a street ramen stall, lone figure holding a clear umbrella, anamorphic 35mm cinema lens, rich cyan and amber color contrast, ultra-detailed reflections.",
  architectural:
    "Monolithic brutalist concrete gallery cantilevered over a misty coastal cliff at dawn, warm interior gallery lights glowing through floor-to-ceiling glass, calm glassy ocean below, architectural photography with tilt-shift 24mm lens, clean geometric lines.",
  macro:
    "Extreme macro photograph of morning dew droplets perched on a vibrant emerald fern frond, each droplet refracting an inverted golden sunrise forest, 100mm macro lens at f/2.8, razor-sharp water surface tension, luminous natural bokeh.",
  product:
    "Minimalist studio product photograph of a brushed titanium mechanical chronograph watch resting on dark volcanic basalt stone, precision rim lighting highlighting beveled sapphire crystal and dial indices, crisp micro-contrast, luxury horology campaign aesthetic.",
  poster:
    "Bold Swiss International Style exhibition poster with crisp Helvetica typography reading 'VEYSTRIX 2026' in stark off-white and vermilion red on matte charcoal paper, asymmetric geometric grid composition, subtle screenprint ink texture.",
  oil:
    "Dramatic 19th-century romantic oil painting of an alpine glacial valley at sunset, towering snow-dusted peaks bathed in alpenglow, winding turquoise river below, visible impasto brushwork, luminous atmospheric perspective.",
};

const ASPECT_MAP = {
  "1:1": { draft: [768, 768], "1mp": [1024, 1024], "2mp": [1408, 1408], "4mp": [2048, 2048], "16mp": [4096, 4096] },
  "3:2": { draft: [864, 576], "1mp": [1248, 832], "2mp": [1728, 1152], "4mp": [2496, 1664], "16mp": [3840, 2560] },
  "2:3": { draft: [576, 864], "1mp": [832, 1248], "2mp": [1152, 1728], "4mp": [1664, 2496], "16mp": [2560, 3840] },
  "16:9": { draft: [960, 544], "1mp": [1344, 768], "2mp": [1920, 1088], "4mp": [2688, 1536], "16mp": [3840, 2176] },
  "9:16": { draft: [544, 960], "1mp": [768, 1344], "2mp": [1088, 1920], "4mp": [1536, 2688], "16mp": [2176, 3840] },
  "4:3": { draft: [832, 640], "1mp": [1184, 880], "2mp": [1600, 1216], "4mp": [2304, 1728], "16mp": [3584, 2688] },
};

const state = {
  model: "h3-image",
  aspect: "1:1",
  tier: "1mp",
  speedPreset: "balanced",
  qualityMode: "fast",
  batchSize: 1,
  seedLocked: false,
  modelMeta: {},
  refDataUrls: [],
  gallery: [],
  galleryFilter: "all",
  selectedJob: null,
  activeJobId: null,
  activeEs: null,
  zoom: 1,
  panX: 0,
  panY: 0,
  draggingStage: false,
  dragStart: { x: 0, y: 0 },
  nodes: [],
  nodePositions: null,
};

const $ = (id) => document.getElementById(id);

function toast(msg) {
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = msg;
  $("toast-root").appendChild(el);
  setTimeout(() => el.remove(), 3200);
}

/* ---------------- Resolution & Model Sync ---------------- */
function computeSize() {
  if (state.aspect === "auto") {
    $("size").value = "auto";
    $("size-readout").textContent = "Auto (<Picture 1>)";
    return;
  }
  const pair = (ASPECT_MAP[state.aspect] && ASPECT_MAP[state.aspect][state.tier]) || [1024, 1024];
  $("size").value = `${pair[0]}x${pair[1]}`;
  $("size-readout").textContent = `${pair[0]} × ${pair[1]}`;
}

function syncModelUI() {
  state.model = "h3-image";
  $("model").value = "h3-image";
  const info = state.modelMeta["h3-image"];
  const pill = $("model-status");
  if (info) {
    $("license-badge").textContent = info.license_badge || "";
    pill.textContent = info.ready ? info.message : info.message;
    pill.className = "status-pill" + (info.ready ? " ready" : "");
    const tag = $("engine-tier-tag");
    if (tag && info.message) {
      tag.textContent = info.message.includes("W8A8") ? "W8A8 Metal" : "BF16 · 6-Step";
    }
  }
  computeSize();
  renderNodes();
}

/* ---------------- Reference Images ---------------- */
function renderRefs() {
  $("ref-counter").textContent = `(${state.refDataUrls.length}/16)`;
  $("btn-clear-refs").style.display = state.refDataUrls.length ? "inline" : "none";
  const grid = $("ref-grid");
  grid.innerHTML = "";
  state.refDataUrls.forEach((url, idx) => {
    const card = document.createElement("div");
    card.className = "ref-card";
    card.innerHTML = `
      <img src="${url}" alt="Reference ${idx + 1}" />
      <button type="button" class="ref-del" title="Remove">×</button>
      <button type="button" class="ref-pill" title="Insert tag into prompt">&lt;Picture ${idx + 1}&gt;</button>
    `;
    card.querySelector(".ref-del").onclick = () => {
      state.refDataUrls.splice(idx, 1);
      renderRefs();
      renderNodes();
    };
    card.querySelector(".ref-pill").onclick = () => {
      const p = $("prompt");
      p.value = (p.value ? p.value + " " : "") + `<Picture ${idx + 1}>`;
      updatePromptStats();
      p.focus();
    };
    grid.appendChild(card);
  });
}

async function addRefFiles(fileList) {
  const files = Array.from(fileList || []).filter((f) => f.type.startsWith("image/"));
  const room = 16 - state.refDataUrls.length;
  for (const file of files.slice(0, room)) {
    const url = await new Promise((resolve, reject) => {
      const fr = new FileReader();
      fr.onload = () => resolve(fr.result);
      fr.onerror = reject;
      fr.readAsDataURL(file);
    });
    state.refDataUrls.push(url);
  }
  renderRefs();
  renderNodes();
}

async function addRefFromImageUrl(imgUrl) {
  if (state.refDataUrls.length >= 16) {
    toast("Reference tray full (16 max)");
    return;
  }
  const resp = await fetch(imgUrl);
  const blob = await resp.blob();
  const dataUrl = await new Promise((resolve) => {
    const fr = new FileReader();
    fr.onload = () => resolve(fr.result);
    fr.readAsDataURL(blob);
  });
  state.refDataUrls.push(dataUrl);
  renderRefs();
  renderNodes();
  toast(`Added as <Picture ${state.refDataUrls.length}>`);
}

/* ---------------- Zoom & Pan Canvas ---------------- */
function applyTransform() {
  $("stage-transform").style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
  $("zoom-readout").textContent = state.zoom === 1 && state.panX === 0 && state.panY === 0 ? "Fit" : `${Math.round(state.zoom * 100)}%`;
}

function resetZoom() {
  state.zoom = 1;
  state.panX = 0;
  state.panY = 0;
  applyTransform();
}

function showCanvasImage(src, jobObj = null) {
  $("empty-state").style.display = "none";
  const img = $("stage-image");
  img.src = src;
  img.style.display = "block";
  if (jobObj && jobObj.image_url) {
    $("canvas-actions").style.display = "flex";
    $("btn-download-current").href = jobObj.image_url;
    $("btn-download-current").download = `${jobObj.job_id}.png`;
  }
}

/* ---------------- Telemetry HUD ---------------- */
function updateTelemetry(d) {
  const statusText = d.error ? `Error: ${d.error}` : (d.phase || d.status || "Idle");
  $("m-status").textContent = statusText;
  $("m-rows").textContent = d.step ? `Step ${d.step}/${d.total_steps || 6} · L${d.rows_done}/${d.rows_total}` : `${d.rows_done || 0} / ${d.rows_total || 50}`;
  $("m-speed").textContent = d.tokens_per_sec ? `${d.tokens_per_sec} lyr/s` : "— lyr/s";
  $("m-eta").textContent = d.eta_sec != null ? `ETA ${d.eta_sec}s` : "ETA —";
  $("m-elapsed").textContent = `${d.elapsed_sec || 0}s`;
  $("m-ram").textContent = d.peak_ram_mb ? `RAM ${d.pool_resident_mb} MB (Peak ${d.peak_ram_mb} MB)` : `RAM ${d.pool_resident_mb || 0} MB`;
  $("m-cache").style.display = d.prompt_cached ? "inline-block" : "none";

  // Stage badges
  const stage = d.status === "done" ? 4 : (d.stage || 0);
  [1, 2, 3].forEach((s) => {
    const el = $(`st-${s}`);
    el.className = "hud-stage" + (stage > s ? " done" : stage === s ? " active" : "");
  });
  const tm = d.timings || {};
  $("t-te").textContent = tm.text_encoder_s != null ? `${tm.text_encoder_s}s` : (stage === 1 ? "…" : "—");
  $("t-dit").textContent = tm.denoise_s != null ? `${tm.denoise_s}s` : (stage === 2 ? "…" : "—");
  $("t-vae").textContent = tm.vae_s != null ? `${tm.vae_s}s` : (stage === 3 ? "…" : "—");

  // Overall progress %
  let pct = 0;
  if (d.status === "done") pct = 100;
  else if (stage === 1) pct = Math.min(18, (d.rows_done / Math.max(1, d.rows_total)) * 18);
  else if (stage === 2) {
    const stepFrac = (((d.step || 1) - 1) * (d.rows_total || 50) + (d.rows_done || 0)) / Math.max(1, (d.total_steps || 6) * (d.rows_total || 50));
    pct = 18 + stepFrac * 74;
  } else if (stage === 3) pct = 94;
  $("progress-fill").style.width = `${Math.round(pct)}%`;

  if (d.preview_b64) {
    showCanvasImage(`data:image/png;base64,${d.preview_b64}`, null);
  } else if (d.image_url) {
    showCanvasImage(d.image_url, d);
  }
  updateNodeExecutionState(d);
}

/* ---------------- Gallery & Inspector ---------------- */
function selectJob(item) {
  state.selectedJob = item;
  if (item.image_url) showCanvasImage(item.image_url, item);
  updateTelemetry(item);
  renderInspector(item);
  document.querySelectorAll(".gal-card").forEach((el) => {
    el.classList.toggle("selected", el.dataset.id === item.job_id);
  });
}

function renderInspector(item) {
  const body = $("inspector-body");
  if (!item) {
    body.innerHTML = `<p class="muted small">Select any generated image to inspect parameters, stage timings, and metadata.</p>`;
    return;
  }
  const tm = item.timings || {};
  body.innerHTML = `
    <div class="insp-card">
      <h4>Prompt</h4>
      <div style="font-size:12px;white-space:pre-wrap;word-break:break-word;">${escapeHtml(item.prompt)}</div>
    </div>
    <div class="insp-card">
      <h4>Generation Specs</h4>
      <div class="insp-row"><span>Model</span><code>${item.model}</code></div>
      <div class="insp-row"><span>Output</span><code>${item.width}×${item.height}</code></div>
      <div class="insp-row"><span>Internal Canvas</span><code>${item.canvas_width || item.width}×${item.canvas_height || item.height}</code></div>
      <div class="insp-row"><span>Quality Mode</span><code>${item.quality_mode || "fast"}</code></div>
      <div class="insp-row"><span>Seed</span><code>${item.seed}</code></div>
      <div class="insp-row"><span>References</span><code>${item.ref_count || 0}</code></div>
    </div>
    <div class="insp-card">
      <h4>Performance Telemetry</h4>
      <div class="insp-row"><span>Stage 1 (Qwen3-VL)</span><code>${tm.text_encoder_s ?? "—"}s</code></div>
      <div class="insp-row"><span>Stage 2 (DiT)</span><code>${tm.denoise_s ?? "—"}s</code></div>
      <div class="insp-row"><span>Stage 3 (VAE)</span><code>${tm.vae_s ?? "—"}s</code></div>
      <div class="insp-row"><span>Total Time</span><code>${item.elapsed_sec}s</code></div>
      <div class="insp-row"><span>Peak Metal RAM</span><code>${item.peak_ram_mb || item.pool_resident_mb || 0} MB</code></div>
    </div>
    <div class="insp-actions">
      <button type="button" class="tb-btn" id="insp-remix">Remix Params</button>
      <button type="button" class="tb-btn" id="insp-ref">Use as Ref</button>
      <a class="tb-btn" href="${item.image_url}" download="${item.job_id}.png" style="text-align:center;">Save PNG</a>
      <button type="button" class="tb-btn" id="insp-copy-link">Copy Link</button>
    </div>
  `;
  $("insp-remix").onclick = () => remixJob(item);
  $("insp-ref").onclick = () => addRefFromImageUrl(item.image_url);
  $("insp-copy-link").onclick = () => {
    navigator.clipboard.writeText(window.location.origin + item.permalink);
    toast("Permalink copied");
  };
}

function remixJob(item) {
  state.model = item.model;
  $("prompt").value = item.prompt;
  $("seed").value = item.seed;
  if (item.quality_mode) {
    state.qualityMode = item.quality_mode;
    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.quality === state.qualityMode));
  }
  syncModelUI();
  updatePromptStats();
  toast(`Loaded parameters from ${item.job_id}`);
}

function renderGallery() {
  const q = ($("gal-search").value || "").trim().toLowerCase();
  const items = state.gallery.filter((it) => {
    if (state.galleryFilter === "fav" && !it.favorite) return false;
    if (state.galleryFilter === "h3-image" && it.model !== "h3-image") return false;
    if (state.galleryFilter === "nemotron" && it.model !== "nemotron") return false;
    if (q && !(it.prompt || "").toLowerCase().includes(q) && !String(it.seed).includes(q)) return false;
    return true;
  });
  $("gal-count").textContent = String(state.gallery.length);
  const root = $("gallery");
  root.innerHTML = "";
  for (const item of items) {
    const card = document.createElement("div");
    card.className = "gal-card" + (state.selectedJob && state.selectedJob.job_id === item.job_id ? " selected" : "");
    card.dataset.id = item.job_id;
    card.innerHTML = `
      <img src="${item.image_url}" loading="lazy" alt="render" />
      <div class="gal-overlay">
        <button type="button" class="gal-mini ${item.favorite ? "fav" : ""}" data-act="fav" title="Star">★</button>
        <button type="button" class="gal-mini" data-act="remix" title="Load Parameters">↻</button>
        <button type="button" class="gal-mini" data-act="del" title="Delete">✕</button>
      </div>
      <div class="gal-foot">
        <div class="gal-prompt">${escapeHtml(item.prompt || "Untitled")}</div>
        <div>${item.width}×${item.height} · ${item.elapsed_sec}s</div>
      </div>
    `;
    card.onclick = (e) => {
      const act = e.target && e.target.dataset && e.target.dataset.act;
      if (act === "fav") {
        e.stopPropagation();
        toggleFavorite(item.job_id);
        return;
      }
      if (act === "remix") {
        e.stopPropagation();
        remixJob(item);
        return;
      }
      if (act === "del") {
        e.stopPropagation();
        deleteJob(item.job_id);
        return;
      }
      selectJob(item);
    };
    root.appendChild(card);
  }
  syncCompareSelectors();
}

async function toggleFavorite(jobId) {
  const res = await fetch(`/api/jobs/${jobId}/favorite`, { method: "POST" });
  if (res.ok) {
    await refreshGallery();
  }
}

async function deleteJob(jobId) {
  const res = await fetch(`/api/jobs/${jobId}`, { method: "DELETE" });
  if (res.ok) {
    if (state.selectedJob && state.selectedJob.job_id === jobId) {
      state.selectedJob = null;
    }
    await refreshGallery();
    toast("Render deleted");
  }
}

/* ---------------- Visual Node Pipeline Graph ---------------- */
const DEFAULT_NODES = [
  { id: "prompt", title: "Prompt & Style", stage: 0, x: 40, y: 120, ports: ["out"] },
  { id: "refs", title: "Reference Vision", stage: 1, x: 40, y: 340, ports: ["out"] },
  { id: "te", title: "Qwen3-VL Encoder", stage: 1, x: 340, y: 200, ports: ["in", "out"] },
  { id: "dit", title: "PDD 6-Step DiT", stage: 2, x: 640, y: 200, ports: ["in", "out"] },
  { id: "vae", title: "Batched ViT VAE", stage: 3, x: 940, y: 200, ports: ["in", "out"] },
  { id: "out", title: "PNG + Sidecar", stage: 4, x: 1120, y: 390, ports: ["in"] },
];

const NODE_EDGES = [
  ["prompt", "te"],
  ["refs", "te"],
  ["te", "dit"],
  ["dit", "vae"],
  ["vae", "out"],
];

function getNodeData(id) {
  const size = $("size").value;
  const seed = $("seed").value;
  const cache = $("cache-limit").value;
  const tiles = $("batch-tiles").value;
  const words = ($("prompt").value.trim().split(/\s+/).filter(Boolean)).length;
  switch (id) {
    case "prompt":
      return { badge: `${words} words`, rows: [["Model", state.model], ["Seed", seed], ["Batch", `${state.batchSize}×`]] };
    case "refs":
      return { badge: `${state.refDataUrls.length} refs`, rows: [["Encoder", "VisionTower 27L"], ["DeepStack", "Blocks 8/16/24"], ["Max Refs", "16"]] };
    case "te":
      return { badge: "50 Layers", rows: [["Hidden", "5120 BF16"], ["Prefetch", "mx.async_eval"], ["Cache Cap", `${cache} GB`]] };
    case "dit":
      return { badge: "33.1B · 6 Steps", rows: [["Mode", state.qualityMode], ["Target", size], ["AdaLN", "Preloaded"]] };
    case "vae":
      return { badge: `${tiles}× Batch`, rows: [["Arch", "24L 2D ViT"], ["Tile Size", "256×256"], ["Preview", $("live-preview").checked ? "Live" : "Off"]] };
    default:
      return { badge: "Local Disk", rows: [["Format", "RGB PNG"], ["Metadata", "JSON Sidecar"], ["Gallery", `${state.gallery.length} items`]] };
  }
}

function renderNodes() {
  if (!state.nodePositions) {
    state.nodePositions = {};
    DEFAULT_NODES.forEach((n) => { state.nodePositions[n.id] = { x: n.x, y: n.y }; });
  }
  const layer = $("node-layer");
  layer.innerHTML = "";
  for (const n of DEFAULT_NODES) {
    const pos = state.nodePositions[n.id];
    const info = getNodeData(n.id);
    const el = document.createElement("div");
    el.className = "pipe-node";
    el.id = `pnode-${n.id}`;
    el.style.left = `${pos.x}px`;
    el.style.top = `${pos.y}px`;
    el.innerHTML = `
      ${n.ports.includes("in") ? '<span class="pn-port in"></span>' : ""}
      ${n.ports.includes("out") ? '<span class="pn-port out"></span>' : ""}
      <div class="pn-head">
        <span class="pn-title">${n.title}</span>
        <span class="pn-badge">${info.badge}</span>
      </div>
      <div class="pn-body">
        ${info.rows.map(([k, v]) => `<div class="pn-kv"><span>${k}</span><strong>${v}</strong></div>`).join("")}
      </div>
    `;
    const head = el.querySelector(".pn-head");
    head.onmousedown = (e) => {
      e.preventDefault();
      const sx = e.clientX - pos.x;
      const sy = e.clientY - pos.y;
      const onMove = (ev) => {
        pos.x = Math.max(10, ev.clientX - sx);
        pos.y = Math.max(10, ev.clientY - sy);
        el.style.left = `${pos.x}px`;
        el.style.top = `${pos.y}px`;
        drawWires();
      };
      const onUp = () => {
        window.removeEventListener("mousemove", onMove);
        window.removeEventListener("mouseup", onUp);
      };
      window.addEventListener("mousemove", onMove);
      window.addEventListener("mouseup", onUp);
    };
    layer.appendChild(el);
  }
  drawWires();
}

function drawWires() {
  const svg = $("node-wires");
  svg.innerHTML = "";
  for (const [fromId, toId] of NODE_EDGES) {
    const a = state.nodePositions[fromId];
    const b = state.nodePositions[toId];
    if (!a || !b) continue;
    const x1 = a.x + 236;
    const y1 = a.y + 51;
    const x2 = b.x;
    const y2 = b.y + 51;
    const dx = Math.max(60, Math.abs(x2 - x1) * 0.48);
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "rgba(99, 102, 241, 0.55)");
    path.setAttribute("stroke-width", "2.2");
    svg.appendChild(path);
  }
}

function updateNodeExecutionState(d) {
  const stage = d.status === "done" ? 4 : (d.stage || 0);
  DEFAULT_NODES.forEach((n) => {
    const el = $(`pnode-${n.id}`);
    if (!el) return;
    el.classList.remove("running", "done");
    if (d.status === "running" && n.stage === stage) el.classList.add("running");
    else if (stage > n.stage && stage > 0) el.classList.add("done");
  });
}

/* ---------------- Compare A/B ---------------- */
function syncCompareSelectors() {
  const opts = [];
  state.refDataUrls.forEach((u, i) => opts.push({ label: `<Picture ${i + 1}> (Ref)`, src: u }));
  state.gallery.forEach((g) => opts.push({ label: `${g.job_id} · Seed ${g.seed} (${g.width}×${g.height})`, src: g.image_url }));
  ["compare-a", "compare-b"].forEach((id, idx) => {
    const sel = $(id);
    const prev = sel.value;
    sel.innerHTML = opts.map((o) => `<option value="${o.src}">${escapeHtml(o.label)}</option>`).join("");
    if (prev && opts.some((o) => o.src === prev)) sel.value = prev;
    else if (opts[idx]) sel.value = opts[idx].src;
  });
  updateCompareImages();
}

function updateCompareImages() {
  const a = $("compare-a").value;
  const b = $("compare-b").value;
  if (!a || !b) {
    $("compare-empty").style.display = "block";
    $("compare-frame").style.display = "none";
    return;
  }
  $("compare-empty").style.display = "none";
  $("compare-frame").style.display = "block";
  $("cmp-img-a").src = a;
  $("cmp-img-b").src = b;
}

/* ---------------- Queue & Job Execution ---------------- */
async function refreshQueue() {
  const res = await fetch("/api/queue");
  const data = await res.json();
  const items = data.items || [];
  $("queue-count").textContent = String(items.length);
  $("queue-dot").className = "dot" + (items.length ? " running" : " idle");
  const list = $("queue-list");
  if (!items.length) {
    list.innerHTML = `<div class="muted small">No active or queued jobs.</div>`;
    return;
  }
  list.innerHTML = items.map((j) => `
    <div class="qd-item">
      <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
        <strong>${j.status.toUpperCase()}</strong>
        <button type="button" class="link-btn" onclick="cancelJob('${j.job_id}')">Cancel</button>
      </div>
      <div class="muted" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${escapeHtml(j.prompt)}</div>
      <div class="muted small">${j.width}×${j.height} · Seed ${j.seed}</div>
    </div>
  `).join("");
}

window.cancelJob = async (jobId) => {
  await fetch(`/api/jobs/${jobId}/cancel`, { method: "POST" });
  refreshQueue();
};

function attachJob(jobId) {
  state.activeJobId = jobId;
  if (state.activeEs) state.activeEs.close();
  $("btn-cancel").style.display = "block";
  $("btn-gen-label").textContent = "Queue Another";
  state.activeEs = new EventSource(`/api/jobs/${jobId}/events`);
  state.activeEs.onmessage = (ev) => {
    const d = JSON.parse(ev.data);
    updateTelemetry(d);
    if (d.status === "done" || d.status === "error" || d.status === "cancelled") {
      state.activeEs.close();
      $("btn-cancel").style.display = "none";
      $("btn-gen-label").textContent = "Generate Image";
      refreshGallery();
      refreshQueue();
      if (d.status === "done") {
        toast(`Rendered in ${d.elapsed_sec}s`);
        selectJob(d);
      }
    }
  };
}

async function triggerGenerate() {
  const prompt = $("prompt").value.trim();
  if (!prompt) {
    toast("Enter a prompt first");
    $("prompt").focus();
    return;
  }
  const seedInput = Number($("seed").value);
  const payload = {
    model: "h3-image",
    prompt,
    size: $("size").value,
    seed: seedInput,
    live_preview: $("live-preview").checked,
    quality_mode: state.speedPreset === "ultra" ? "4mp" : "fast",
    speed_preset: state.speedPreset,
    resident_blocks: Number($("resident-blocks").value),
    cache_limit_gb: Number($("cache-limit").value),
    batch_tiles: Number($("batch-tiles").value),
    batch_size: state.batchSize,
    reference_images: state.refDataUrls.slice(0, 16),
  };
  const res = await fetch("/api/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    $("m-status").textContent = `Error: ${data.error}`;
    toast(data.error);
    return;
  }
  if (!state.seedLocked) {
    $("seed").value = seedInput + state.batchSize;
  }
  history.replaceState(null, "", data.redirect_url);
  attachJob(data.job_id);
  refreshQueue();
  if (state.batchSize > 1) toast(`Queued ${state.batchSize} variations`);
}

/* ---------------- API Loaders ---------------- */
async function refreshStatus() {
  const res = await fetch("/api/status");
  const data = await res.json();
  state.modelMeta = data.models || {};
  $("app-version").textContent = `v${data.version}`;
  if (data.system) {
    $("hw-chip").textContent = `${data.system.chip} · ${data.system.ram_gb} GB`;
  }
  syncModelUI();
}

async function refreshGallery() {
  const res = await fetch("/api/gallery");
  const data = await res.json();
  state.gallery = data.items || [];
  renderGallery();
  renderNodes();
}

function updatePromptStats() {
  const words = ($("prompt").value.trim().split(/\s+/).filter(Boolean)).length;
  $("prompt-stats").textContent = `${words} ${words === 1 ? "word" : "words"}`;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/* ---------------- Event Wiring ---------------- */
function initEvents() {
  // Workspace view tabs
  document.querySelectorAll(".mode-tab").forEach((tab) => {
    tab.onclick = () => {
      document.querySelectorAll(".mode-tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".view-pane").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      $(`view-${tab.dataset.mode}`).classList.add("active");
      if (tab.dataset.mode === "nodes") renderNodes();
      if (tab.dataset.mode === "compare") syncCompareSelectors();
    };
  });

  // Model cards
  document.querySelectorAll(".model-card").forEach((c) => {
    c.onclick = () => { state.model = c.dataset.model; syncModelUI(); };
  });
  $("btn-license-info").onclick = () => {
    const b = $("license-badge");
    b.style.display = b.style.display === "none" ? "block" : "none";
  };

  // Prompt tools
  $("prompt").oninput = () => { updatePromptStats(); renderNodes(); };
  $("prompt-preset").onchange = (e) => {
    if (e.target.value && PRESET_PROMPTS[e.target.value]) {
      $("prompt").value = PRESET_PROMPTS[e.target.value];
      updatePromptStats();
      renderNodes();
    }
    e.target.value = "";
  };
  $("btn-clear-prompt").onclick = () => { $("prompt").value = ""; updatePromptStats(); };
  document.querySelectorAll(".chip").forEach((ch) => {
    ch.onclick = () => {
      const p = $("prompt");
      const sep = p.value.trim() ? ", " : "";
      p.value = p.value.trim() + sep + ch.dataset.add;
      updatePromptStats();
    };
  });

  // Refs drop / click / paste
  const dz = $("drop-zone");
  const rf = $("ref-files");
  dz.onclick = () => rf.click();
  rf.onchange = () => { addRefFiles(rf.files); rf.value = ""; };
  dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("dragover"); };
  dz.ondragleave = () => dz.classList.remove("dragover");
  dz.ondrop = (e) => { e.preventDefault(); dz.classList.remove("dragover"); addRefFiles(e.dataTransfer.files); };
  $("btn-clear-refs").onclick = () => { state.refDataUrls = []; renderRefs(); renderNodes(); };
  window.addEventListener("paste", (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    const imgs = [];
    for (const it of items) {
      if (it.type.startsWith("image/")) imgs.push(it.getAsFile());
    }
    if (imgs.length) addRefFiles(imgs);
  });

  // Aspect & Tier
  document.querySelectorAll(".aspect-btn").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll(".aspect-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.aspect = b.dataset.aspect;
      computeSize();
      renderNodes();
    };
  });
  document.querySelectorAll(".tier-btn").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll(".tier-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.tier = b.dataset.tier;
      computeSize();
      renderNodes();
    };
  });

  // Theme toggle (Light default)
  $("btn-theme").onclick = () => {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    document.documentElement.setAttribute("data-theme", isDark ? "light" : "dark");
    $("btn-theme").textContent = isDark ? "🌙" : "☀️";
  };

  // Speed preset & Batch & Seed
  document.querySelectorAll(".seg-btn").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll(".seg-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.speedPreset = b.dataset.preset;
      state.qualityMode = state.speedPreset === "ultra" ? "4mp" : "fast";
      renderNodes();
    };
  });
  document.querySelectorAll(".batch-btn").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll(".batch-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.batchSize = Number(b.dataset.batch);
      renderNodes();
    };
  });
  $("btn-rand-seed").onclick = () => { $("seed").value = Math.floor(Math.random() * 2147483647); renderNodes(); };
  $("btn-lock-seed").onclick = () => {
    state.seedLocked = !state.seedLocked;
    $("btn-lock-seed").textContent = state.seedLocked ? "🔒" : "🔓";
    $("btn-lock-seed").classList.toggle("locked", state.seedLocked);
  };


  // Generate & Cancel
  $("btn-generate").onclick = triggerGenerate;
  $("btn-node-run").onclick = triggerGenerate;
  $("btn-cancel").onclick = () => { if (state.activeJobId) window.cancelJob(state.activeJobId); };

  // Zoom / Pan
  $("btn-zoom-in").onclick = () => { state.zoom = Math.min(4, state.zoom * 1.25); applyTransform(); };
  $("btn-zoom-out").onclick = () => { state.zoom = Math.max(0.25, state.zoom / 1.25); applyTransform(); };
  $("btn-zoom-fit").onclick = resetZoom;
  $("btn-zoom-100").onclick = () => { state.zoom = 1; state.panX = 0; state.panY = 0; applyTransform(); };
  const stage = $("canvas-stage");
  stage.addEventListener("wheel", (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    state.zoom = Math.max(0.25, Math.min(4, state.zoom * factor));
    applyTransform();
  }, { passive: false });
  stage.onmousedown = (e) => {
    state.draggingStage = true;
    state.dragStart = { x: e.clientX - state.panX, y: e.clientY - state.panY };
  };
  window.addEventListener("mousemove", (e) => {
    if (!state.draggingStage) return;
    state.panX = e.clientX - state.dragStart.x;
    state.panY = e.clientY - state.dragStart.y;
    applyTransform();
  });
  window.addEventListener("mouseup", () => { state.draggingStage = false; });

  // Canvas quick actions
  $("btn-use-ref").onclick = () => { if (state.selectedJob && state.selectedJob.image_url) addRefFromImageUrl(state.selectedJob.image_url); };
  $("btn-send-compare").onclick = () => { document.querySelector('.mode-tab[data-mode="compare"]').click(); };

  // Compare slider
  const cmpFrame = $("compare-frame");
  let draggingCmp = false;
  const setCmpPos = (clientX) => {
    const rect = cmpFrame.getBoundingClientRect();
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    $("cmp-clip").style.width = `${pct}%`;
    $("cmp-divider").style.left = `${pct}%`;
  };
  cmpFrame.onmousedown = (e) => { draggingCmp = true; setCmpPos(e.clientX); };
  window.addEventListener("mousemove", (e) => { if (draggingCmp) setCmpPos(e.clientX); });
  window.addEventListener("mouseup", () => { draggingCmp = false; });
  $("compare-a").onchange = updateCompareImages;
  $("compare-b").onchange = updateCompareImages;

  // Node workflow export/import/layout
  $("btn-node-layout").onclick = () => { state.nodePositions = null; renderNodes(); toast("Graph auto-laid out"); };
  $("btn-export-wf").onclick = () => {
    const wf = {
      schema: "veystrix-render-workflow/v1",
      model: state.model,
      prompt: $("prompt").value,
      size: $("size").value,
      seed: Number($("seed").value),
      quality_mode: state.qualityMode,
      cache_limit_gb: Number($("cache-limit").value),
      batch_tiles: Number($("batch-tiles").value),
      nodes: state.nodePositions,
    };
    const blob = new Blob([JSON.stringify(wf, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "veystrix-workflow.json";
    a.click();
    toast("Workflow JSON exported");
  };
  $("btn-import-wf").onclick = () => $("wf-file-input").click();
  $("wf-file-input").onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      const wf = JSON.parse(await file.text());
      if (wf.model) state.model = wf.model;
      if (wf.prompt != null) $("prompt").value = wf.prompt;
      if (wf.seed != null) $("seed").value = wf.seed;
      if (wf.quality_mode) state.qualityMode = wf.quality_mode;
      if (wf.nodes) state.nodePositions = wf.nodes;
      syncModelUI();
      updatePromptStats();
      toast("Workflow imported");
    } catch {
      toast("Invalid workflow JSON");
    }
    e.target.value = "";
  };

  // Right rail & queue drawer
  $("btn-toggle-gallery").onclick = () => $("workspace").classList.toggle("gallery-collapsed");
  document.querySelectorAll(".rail-tab").forEach((t) => {
    t.onclick = () => {
      document.querySelectorAll(".rail-tab").forEach((x) => x.classList.remove("active"));
      document.querySelectorAll(".rail-pane").forEach((x) => x.classList.remove("active"));
      t.classList.add("active");
      $(`rail-${t.dataset.rail}`).classList.add("active");
    };
  });
  $("gal-search").oninput = renderGallery;
  document.querySelectorAll(".gf-btn").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll(".gf-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.galleryFilter = b.dataset.filter;
      renderGallery();
    };
  });
  $("btn-queue").onclick = () => {
    const d = $("queue-drawer");
    d.style.display = d.style.display === "none" ? "flex" : "none";
    refreshQueue();
  };
  $("btn-close-queue").onclick = () => { $("queue-drawer").style.display = "none"; };

  // Global keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      triggerGenerate();
    } else if (e.key === "Escape" && state.activeJobId) {
      window.cancelJob(state.activeJobId);
    }
  });
}

/* ---------------- Boot ---------------- */
initEvents();
const urlParams = new URLSearchParams(window.location.search);
if (urlParams.get("job")) {
  fetch(`/api/jobs/${urlParams.get("job")}`)
    .then((r) => (r.ok ? r.json() : null))
    .then((d) => { if (d) selectJob(d); });
}
refreshStatus();
refreshGallery();
refreshQueue();
