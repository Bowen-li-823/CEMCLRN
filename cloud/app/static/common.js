// Shared helpers for the dashboard and labeling pages.
const api = async (path, opts = {}) => {
  const token = localStorage.getItem("adminToken") || "";
  const headers = { ...(opts.headers || {}), "X-Admin-Token": token };
  if (opts.json !== undefined) {
    headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(opts.json);
  }
  const res = await fetch(path, { ...opts, headers });
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch (_) {}
    throw new Error(`${res.status}: ${msg}`);
  }
  return res.json();
};

const pct = (x) => (x === null || x === undefined ? "–" : (100 * x).toFixed(1) + "%");
const num = (x, d = 1) => (x === null || x === undefined ? "–" : Number(x).toFixed(d));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

let CONFIG = null;
async function loadConfig() {
  if (!CONFIG) CONFIG = await api("/api/config");
  return CONFIG;
}
function binColor(label) {
  const key = CONFIG.class_to_bin[label] || "residual";
  return CONFIG.bins[key].color;
}
// Fixed colors per class so charts stay consistent between refreshes.
const CLASS_COLORS = ["#26a69a", "#8d6e63", "#43a047", "#fbc02d", "#1e88e5", "#757575", "#ab47bc", "#ef5350"];
const classColor = (label) => CLASS_COLORS[Math.max(0, CONFIG.classes.indexOf(label)) % CLASS_COLORS.length];

function initTokenInput(el) {
  el.value = localStorage.getItem("adminToken") || "";
  el.addEventListener("change", () => localStorage.setItem("adminToken", el.value));
}
