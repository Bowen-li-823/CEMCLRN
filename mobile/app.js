// WasteWise mobile tier (Tier 1): on-device waste classification with TensorFlow.js.
//  - real-time inference on camera frames with the lightweight mobile model
//  - capture -> upload image + prediction to the cloud tier (offline queue in IndexedDB)
//  - user confirms/corrects the label -> human-verified data for retraining
//  - downloads new model versions from the cloud model registry, caches them for offline use
"use strict";

// ------------------------------------------------------------------ config & state
const FALLBACK_CONFIG = { // used before the first successful /api/config call (offline first launch)
  classes: ["glass", "metal", "organic", "paper", "plastic", "residual"],
  display: { glass: "Glass", metal: "Metal", organic: "Organic", paper: "Paper / Cardboard", plastic: "Plastic", residual: "Residual" },
  class_to_bin: { glass: "recyclable", metal: "recyclable", organic: "compostable", paper: "recyclable", plastic: "recyclable", residual: "residual" },
  bins: {
    compostable: { name: "Compostable / Biodegradable", color: "#2e7d32", tip: "Put in the GREEN bin." },
    recyclable: { name: "Recyclable", color: "#1565c0", tip: "Rinse and dry first. Put in the BLUE bin." },
    residual: { name: "Residual", color: "#424242", tip: "Put in the BLACK bin." },
  },
  low_confidence_threshold: 0.6,
};
const INFER_EVERY_MS = 250;   // live inference interval
const SMOOTH_N = 5;           // average the last N frames to stop the label flickering
const MODEL_KEY = "indexeddb://wastewise-mobile";

const S = {
  apiBase: localStorage.getItem("apiBase") ?? (window.WASTEWISE_API || ""),
  config: JSON.parse(localStorage.getItem("config") || "null") || FALLBACK_CONFIG,
  model: null, meta: null, stream: null, facing: "environment",
  running: false, busy: false, recent: [], lat: [],
  deviceId: localStorage.getItem("deviceId") || newId(),
  current: null,  // id of the capture shown in the result sheet
  history: JSON.parse(localStorage.getItem("history") || "[]"),
};
localStorage.setItem("deviceId", S.deviceId);

const $ = (id) => document.getElementById(id);
const api = (path) => S.apiBase.replace(/\/$/, "") + path;
const labelName = (c) => S.config.display[c] || c;
const binOf = (c) => S.config.bins[S.config.class_to_bin[c] || "residual"];

function newId() {
  if (crypto.randomUUID) return crypto.randomUUID();
  const b = crypto.getRandomValues(new Uint8Array(16));
  return [...b].map((x, i) => ([4, 6, 8, 10].includes(i) ? "-" : "") + x.toString(16).padStart(2, "0")).join("");
}
function toast(msg, ms = 2500) {
  const t = $("toast");
  t.textContent = msg; t.classList.remove("hidden");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.add("hidden"), ms);
}
async function fetchJSON(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  return r.json();
}

// ------------------------------------------------------------------ IndexedDB offline queue
const queue = (() => {
  let dbp;
  const open = () => (dbp ??= new Promise((res, rej) => {
    const r = indexedDB.open("wastewise", 1);
    r.onupgradeneeded = () => r.result.createObjectStore("queue", { keyPath: "id" });
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  }));
  const tx = async (mode, fn) => {
    const db = await open();
    return new Promise((res, rej) => {
      const t = db.transaction("queue", mode);
      const req = fn(t.objectStore("queue"));
      t.oncomplete = () => res(req && req.result);
      t.onerror = () => rej(t.error);
    });
  };
  return {
    put: (v) => tx("readwrite", (s) => s.put(v)),
    get: (k) => tx("readonly", (s) => s.get(k)),
    del: (k) => tx("readwrite", (s) => s.delete(k)),
    all: () => tx("readonly", (s) => s.getAll()),
    count: () => tx("readonly", (s) => s.count()),
  };
})();
// label corrections for captures that were already uploaded (retried until the server accepts them)
const pendingLabels = JSON.parse(localStorage.getItem("pendingLabels") || "{}");
const savePending = () => localStorage.setItem("pendingLabels", JSON.stringify(pendingLabels));

// ------------------------------------------------------------------ model management
async function refreshConfig() {
  try {
    S.config = await fetchJSON(api("/api/config"));
    localStorage.setItem("config", JSON.stringify(S.config));
  } catch (e) { console.warn("config: using cached/fallback", e.message); }
}

async function loadModel(forceCheck = false) {
  $("modelInfo").textContent = "loading model…";
  const cached = JSON.parse(localStorage.getItem("modelMeta") || "null");
  let latest = null;
  try { latest = await fetchJSON(api("/api/models/mobile/latest")); }
  catch (e) { console.warn("model registry unreachable:", e.message); }

  let model = null, meta = null;
  if (latest && (!cached || cached.version !== latest.version)) {
    // New version in the cloud registry -> download it and cache it on the phone.
    model = await tf.loadGraphModel(api(latest.model_url));
    meta = latest;
    try { await model.save(MODEL_KEY); localStorage.setItem("modelMeta", JSON.stringify(meta)); }
    catch (e) { console.warn("could not cache model", e); }
    if (cached) toast(`Updated to model v${meta.version}`);
  } else if (cached) {
    try { model = await tf.loadGraphModel(MODEL_KEY); meta = cached; }        // offline-capable
    catch (e) { if (latest) { model = await tf.loadGraphModel(api(latest.model_url)); meta = latest; } }
  }
  if (!model) {
    $("modelInfo").textContent = "no model";
    if (forceCheck || !latest) toast("No model yet. Check the server URL in ⚙️, or train a model first.", 5000);
    return false;
  }
  if (S.model && S.model !== model) S.model.dispose();
  S.model = model; S.meta = meta;
  tf.tidy(() => { model.predict(tf.zeros([1, meta.img_size, meta.img_size, 3])); }); // warm-up (compiles shaders)
  $("modelInfo").textContent = `model v${meta.version} · ${tf.getBackend()}`;
  updateButtons();
  return true;
}

// ------------------------------------------------------------------ inference
function toProbsTensor(source) {
  return tf.tidy(() => {
    const size = S.meta.img_size;
    const x = tf.browser.fromPixels(source).resizeBilinear([size, size]).toFloat().expandDims(0);
    let y = S.model.predict(x);
    if (Array.isArray(y)) y = y[0];
    else if (!(y instanceof tf.Tensor)) y = Object.values(y)[0]; // named outputs
    return y.squeeze();
  });
}
async function classify(source) {
  const t0 = performance.now();
  const t = toProbsTensor(source);
  const probs = Array.from(await t.data());
  t.dispose();
  return { probs, ms: performance.now() - t0 };
}
const argmax = (a) => a.reduce((bi, v, i) => (v > a[bi] ? i : bi), 0);

function renderLive(probs) {
  const labels = S.meta.labels;
  const i = argmax(probs), c = labels[i], bin = binOf(c);
  $("liveLabel").textContent = `${labelName(c)} · ${(probs[i] * 100).toFixed(0)}%`;
  $("liveBin").textContent = bin.name;
  $("liveBin").style.background = bin.color;
  const top = labels.map((l, j) => [l, probs[j]]).sort((a, b) => b[1] - a[1]).slice(0, 3);
  $("bars").innerHTML = top.map(([l, p]) => `<div class="bar"><span>${labelName(l)}</span>
    <span class="track"><span class="fill" style="width:${(p * 100).toFixed(0)}%"></span></span><span>${(p * 100).toFixed(0)}%</span></div>`).join("");
}

async function liveLoop() {
  if (!S.running) return;
  const v = $("video");
  if (S.model && !S.busy && v.readyState >= 2) {
    S.busy = true;
    try {
      const { probs, ms } = await classify(v);
      S.recent.push(probs); if (S.recent.length > SMOOTH_N) S.recent.shift();
      S.lat.push(ms); if (S.lat.length > 30) S.lat.shift();
      const avg = probs.map((_, j) => S.recent.reduce((s, p) => s + p[j], 0) / S.recent.length);
      renderLive(avg);
      const mean = S.lat.reduce((a, b) => a + b, 0) / S.lat.length;
      $("perf").textContent = `${mean.toFixed(0)} ms/frame`;
    } catch (e) { console.error(e); }
    S.busy = false;
  }
  setTimeout(liveLoop, INFER_EVERY_MS);
}

// ------------------------------------------------------------------ camera
async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    toast("Camera needs HTTPS (or localhost). You can still pick a photo.", 5000);
    return;
  }
  try {
    S.stream?.getTracks().forEach((t) => t.stop());
    S.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: S.facing, width: { ideal: 640 }, height: { ideal: 480 } }, audio: false,
    });
    $("video").srcObject = S.stream;
    await $("video").play();
    $("placeholder").classList.add("hidden");
    $("live").classList.remove("hidden");
    S.running = true; S.recent = [];
    updateButtons();
    liveLoop();
  } catch (e) {
    toast("Camera error: " + e.message, 5000);
  }
}
function updateButtons() {
  $("captureBtn").disabled = !(S.running && S.model);
  $("flipBtn").disabled = !S.running;
}

// ------------------------------------------------------------------ capture & feedback
function frameToCanvas(source, w, h, maxSide = 480) {
  const k = Math.min(1, maxSide / Math.max(w, h));
  const c = document.createElement("canvas");
  c.width = Math.round(w * k); c.height = Math.round(h * k);
  c.getContext("2d").drawImage(source, 0, 0, c.width, c.height);
  return c;
}

async function processCanvas(canvas) {
  if (!S.model) { toast("No model loaded yet."); return; }
  const { probs, ms } = await classify(canvas);
  const i = argmax(probs);
  const blob = await new Promise((res) => canvas.toBlob(res, "image/jpeg", 0.85));
  const item = {
    id: newId(), blob,
    predicted_label: S.meta.labels[i], confidence: probs[i], latency_ms: ms,
    model_version: `mobile-v${S.meta.version}`, device_id: S.deviceId,
    captured_at: new Date().toISOString(), user_label: null,
  };
  const thumb = frameToCanvas(canvas, canvas.width, canvas.height, 96).toDataURL("image/jpeg", 0.7);
  addHistory({ id: item.id, label: item.predicted_label, conf: item.confidence, thumb, synced: false });
  showResult(item, URL.createObjectURL(blob));
  await queue.put(item);
  sync();
}

async function capture() {
  const v = $("video");
  await processCanvas(frameToCanvas(v, v.videoWidth, v.videoHeight));
}

async function pickFile(file) {
  if (!file) return;
  if (!S.model && !(await loadModel(true))) return;
  const img = new Image();
  img.src = URL.createObjectURL(file);
  await img.decode();
  await processCanvas(frameToCanvas(img, img.naturalWidth, img.naturalHeight));
}

function showResult(item, imgUrl) {
  S.current = item.id;
  const c = item.predicted_label, bin = binOf(c);
  $("resImg").src = imgUrl;
  $("resLabel").textContent = labelName(c);
  $("resConf").textContent = `${(item.confidence * 100).toFixed(1)}% confidence · ${item.latency_ms.toFixed(0)} ms on-device`;
  $("resBin").textContent = bin.name;
  $("resBin").style.background = bin.color;
  $("resTip").textContent = bin.tip;
  $("resCloud").textContent = item.confidence < S.config.low_confidence_threshold
    ? "Low confidence: asking the cloud model for a second opinion…" : "";
  $("resSync").textContent = navigator.onLine ? "Uploading…" : "Offline: saved, will upload automatically.";
  $("chips").innerHTML = S.meta.labels.map((l) => `<button class="chip" data-l="${l}">${labelName(l)}</button>`).join("");
  $("chips").querySelectorAll(".chip").forEach((b) => b.addEventListener("click", () => setUserLabel(item.id, b.dataset.l)));
  $("confirmBtn").onclick = () => setUserLabel(item.id, item.predicted_label);
  $("result").classList.remove("hidden");
  $("result").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function setUserLabel(id, label) {
  const queued = await queue.get(id);
  if (queued) { queued.user_label = label; await queue.put(queued); }  // not uploaded yet: send with upload
  pendingLabels[id] = label; savePending();                            // also covers an upload already in flight
  if (S.current === id) {
    $("chips").querySelectorAll(".chip").forEach((b) => b.classList.toggle("sel", b.dataset.l === label));
    $("resSync").textContent = `Thanks! Labeled as ${labelName(label)}.`;
  }
  updateHistory(id, { label, verified: true });
  sync();
}

// ------------------------------------------------------------------ sync with the cloud tier
let syncing = false;
async function sync() {
  if (syncing) return;
  syncing = true;
  try {
    if (navigator.onLine) {
      const items = (await queue.all()).sort((a, b) => a.captured_at.localeCompare(b.captured_at));
      for (const it of items) {
        const fd = new FormData();
        fd.append("image", it.blob, `${it.id}.jpg`);
        for (const k of ["id", "predicted_label", "confidence", "latency_ms", "model_version", "device_id", "captured_at"]) fd.append(k, it[k]);
        if (it.user_label) fd.append("user_label", it.user_label);
        let res;
        try { res = await fetch(api("/api/detections"), { method: "POST", body: fd }); }
        catch (e) { break; }                       // network down -> keep queue, retry later
        if (res.ok) {
          await queue.del(it.id);
          onUploaded(it.id, await res.json());
        } else if (res.status >= 400 && res.status < 500) {
          console.warn("server rejected capture", it.id, res.status); await queue.del(it.id);
        } else break;                              // server error -> retry later
      }
      const queuedIds = new Set((await queue.all()).map((q) => q.id));
      for (const [id, label] of Object.entries(pendingLabels)) {
        if (queuedIds.has(id)) continue;           // will be sent with the upload
        try {
          const r = await fetch(api(`/api/detections/${id}`), {
            method: "PATCH", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ user_label: label, labeled_by: "phone" }),
          });
          if (r.ok || r.status === 404 || r.status === 422) { delete pendingLabels[id]; savePending(); }
        } catch (e) { break; }
      }
    }
  } finally {
    syncing = false;
    const n = await queue.count();
    $("queueInfo").textContent = n;
    $("queueInfo").classList.toggle("hidden", n === 0);
  }
}

function onUploaded(id, d) {
  updateHistory(id, { synced: true });
  if (S.current !== id) return;
  $("resSync").textContent = "☁️ Saved to the cloud.";
  if (d.server_label) {
    $("resCloud").textContent = `Cloud model says: ${labelName(d.server_label)} (${(d.server_confidence * 100).toFixed(0)}%) → ${binOf(d.server_label).name}`;
  } else if ($("resCloud").textContent) {
    $("resCloud").textContent = "Cloud model not available right now.";
  }
}

// ------------------------------------------------------------------ history list
function addHistory(h) {
  S.history.unshift(h); S.history = S.history.slice(0, 10);
  renderHistory();
}
function updateHistory(id, patch) {
  const h = S.history.find((x) => x.id === id);
  if (h) Object.assign(h, patch);
  renderHistory();
}
function renderHistory() {
  localStorage.setItem("history", JSON.stringify(S.history));
  $("history").innerHTML = S.history.map((h) => `<li><img src="${h.thumb}" alt="">
    <div><b>${labelName(h.label)}</b> ${h.verified ? "✔" : ""}<br><span class="muted small">${binOf(h.label).name} · ${(h.conf * 100).toFixed(0)}%</span></div>
    <span class="small">${h.synced ? "☁️" : "⏳"}</span></li>`).join("") || `<li class="muted">No scans yet.</li>`;
}

// ------------------------------------------------------------------ wiring
function setNet() { $("netDot").classList.toggle("on", navigator.onLine); }
$("startBtn").onclick = startCamera;
$("captureBtn").onclick = capture;
$("flipBtn").onclick = () => { S.facing = S.facing === "environment" ? "user" : "environment"; startCamera(); };
$("fileInput").onchange = (e) => pickFile(e.target.files[0]);
$("fileInput2").onchange = (e) => pickFile(e.target.files[0]);
$("closeRes").onclick = () => $("result").classList.add("hidden");
$("settingsBtn").onclick = () => {
  $("apiInput").value = S.apiBase;
  $("deviceInfo").textContent = `Device id: ${S.deviceId.slice(0, 8)} · backend: ${tf.getBackend()}`;
  $("settings").showModal();
};
$("saveSettings").onclick = () => {
  S.apiBase = $("apiInput").value.trim();
  localStorage.setItem("apiBase", S.apiBase);
  refreshConfig().then(() => loadModel(true));
};
$("updateModelBtn").onclick = () => loadModel(true);
window.addEventListener("online", () => { setNet(); sync(); });
window.addEventListener("offline", setNet);
setInterval(sync, 15000);

(async function init() {
  setNet();
  renderHistory();
  if ("serviceWorker" in navigator && window.isSecureContext) navigator.serviceWorker.register("sw.js").catch(() => {});
  await tf.ready();
  await refreshConfig();
  try { await loadModel(); } catch (e) { console.error(e); toast("Model failed to load: " + e.message, 5000); }
  sync();
})();
