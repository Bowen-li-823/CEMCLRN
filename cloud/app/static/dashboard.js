// Cloud dashboard: monitors waste types/trends, model quality and the model registry.
const charts = {};
const $ = (id) => document.getElementById(id);

function dayRange(days) {
  const out = [];
  const now = new Date();
  for (let i = days - 1; i >= 0; i--) {
    const d = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() - i));
    out.push(d.toISOString().slice(0, 10));
  }
  return out;
}

function upsertChart(id, config) {
  if (charts[id]) {
    charts[id].data = config.data;
    charts[id].update("none");
  } else {
    charts[id] = new Chart($(id), config);
  }
}

function renderKpis(s) {
  const k = [
    ["Detections", s.total ?? 0],
    ["Human-verified labels", s.labeled ?? 0],
    ["Field accuracy · phone", pct(s.field_accuracy_mobile)],
    ["Field accuracy · cloud", pct(s.field_accuracy_server)],
    ["On-device latency (avg / p95)", `${num(s.avg_latency_ms, 0)} / ${num(s.p95_latency_ms, 0)} ms`],
    ["Low-confidence rate", pct(s.low_confidence_rate)],
    ["Phone ↔ cloud agreement", pct(s.mobile_server_agreement)],
    ["Active devices", Object.keys(s.devices || {}).length],
  ];
  $("kpis").innerHTML = k.map(([l, v]) => `<div class="kpi"><div class="v">${esc(v)}</div><div class="l">${esc(l)}</div></div>`).join("");
}

function renderCharts(s) {
  const days = dayRange(s.days);
  upsertChart("dailyChart", {
    type: "bar",
    data: {
      labels: days.map((d) => d.slice(5)),
      datasets: s.classes.map((c) => ({
        label: CONFIG.display[c] || c,
        data: days.map((d) => (s.daily[d] || {})[c] || 0),
        backgroundColor: classColor(c),
      })),
    },
    options: { responsive: true, scales: { x: { stacked: true }, y: { stacked: true, beginAtZero: true, ticks: { precision: 0 } } } },
  });
  const bins = Object.keys(CONFIG.bins);
  upsertChart("binChart", {
    type: "doughnut",
    data: {
      labels: bins.map((b) => CONFIG.bins[b].name),
      datasets: [{ data: bins.map((b) => s.by_bin[b] || 0), backgroundColor: bins.map((b) => CONFIG.bins[b].color) }],
    },
    options: { plugins: { legend: { position: "bottom" } } },
  });
  upsertChart("classChart", {
    type: "bar",
    data: {
      labels: s.classes.map((c) => CONFIG.display[c] || c),
      datasets: [{ label: "count", data: s.classes.map((c) => s.by_class[c] || 0), backgroundColor: s.classes.map(classColor) }],
    },
    options: { indexAxis: "y", plugins: { legend: { display: false } }, scales: { x: { beginAtZero: true, ticks: { precision: 0 } } } },
  });
}

function renderRecent(list) {
  $("recent").innerHTML = list.length ? list.map((d) => `
    <div class="thumb">
      <img src="${d.image_url}" loading="lazy" alt="${esc(d.final_label)}">
      <div class="meta">
        <span class="pill" style="background:${d.bin.color}">${esc(CONFIG.display[d.final_label] || d.final_label)}</span>
        <div class="muted">phone: ${esc(d.predicted_label)} (${pct(d.confidence)})</div>
        ${d.server_label ? `<div class="muted">cloud: ${esc(d.server_label)} (${pct(d.server_confidence)})</div>` : ""}
        ${d.user_label ? `<div>✔ verified</div>` : ""}
      </div>
    </div>`).join("") : `<p class="muted">No detections yet. Open the phone app and capture some waste!</p>`;
}

function renderModels(models) {
  const tbody = $("models").querySelector("tbody");
  if (!models.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="muted">No models registered yet. Run training/train.py (see README).</td></tr>`;
    return;
  }
  tbody.innerHTML = models.map((m) => `
    <tr class="${m.is_active ? "active" : ""}">
      <td>${esc(m.kind)}</td><td>v${m.version}</td><td>${esc(m.created_at.slice(0, 16).replace("T", " "))}</td>
      <td>${esc(m.metadata.backbone || "–")}</td>
      <td>${pct(m.metrics.test_accuracy)}</td><td>${num(m.metrics.test_macro_f1, 3)}</td>
      <td>${num(m.metrics.size_mb, 1)}</td><td>${num(m.metrics.latency_ms, 1)} ${esc(m.metrics.latency_device || "")}</td>
      <td>${m.metrics.train_images ?? "–"}</td>
      <td>${m.is_active ? "active" : `<button class="secondary" data-kind="${esc(m.kind)}" data-version="${m.version}">Activate</button>`}</td>
    </tr>`).join("");
  tbody.querySelectorAll("button[data-version]").forEach((b) =>
    b.addEventListener("click", async () => {
      try {
        await api(`/api/models/${b.dataset.kind}/${b.dataset.version}/activate`, { method: "POST" });
        refresh();
      } catch (e) { alert(e.message); }
    }));
}

async function refreshTraining() {
  const st = await api("/api/retrain/status");
  $("trainLog").textContent = st.log_tail || "No training run yet.";
  $("trainLog").scrollTop = $("trainLog").scrollHeight;
  $("retrainBtn").disabled = st.running;
  $("retrainBtn").textContent = st.running ? "Training…" : "Start retraining";
}

async function refresh() {
  try {
    await loadConfig();
    const days = $("days").value;
    const [s, models, recent] = await Promise.all([
      api(`/api/stats?days=${days}`), api("/api/models"), api("/api/detections?limit=12"),
    ]);
    renderKpis(s); renderCharts(s); renderModels(models); renderRecent(recent);
    await refreshTraining();
    $("updated").textContent = "updated " + new Date().toLocaleTimeString();
  } catch (e) {
    $("updated").textContent = "⚠ " + e.message;
  }
}

$("retrainBtn").addEventListener("click", async () => {
  const kinds = [];
  if ($("kMobile").checked) kinds.push("mobile");
  if ($("kServer").checked) kinds.push("server");
  const seed_dirs = $("seeds").value.split(",").map((s) => s.trim()).filter(Boolean);
  try {
    await api("/api/retrain", { method: "POST", json: { kinds, epochs: Number($("epochs").value), seed_dirs } });
    refreshTraining();
  } catch (e) { alert(e.message); }
});
$("days").addEventListener("change", refresh);
initTokenInput($("token"));
refresh();
setInterval(refresh, 10000); // live updates during the demo
