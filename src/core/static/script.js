// Agentic Sentinel console — front end (no external libraries).

const $ = (id) => document.getElementById(id);

const scenarioSelect = $("scenarioSelect");
const runBtn = $("runBtn");
const alertBar = $("alertBar");

let scenarios = [];
let cycleTimer = null;
let running = false;

const COLORS = {
  grid: "#1f2a37",
  axis: "#566474",
  text: "#8a97a6",
  amp: "#3ea6c4",
  phase: "#b48ef0",
  bar: "#3ea6c4",
  barHigh: "#f0a92e",
  median: "#e5484d",
};

/* ---------------- helpers ---------------- */

function titleCase(s) {
  return String(s).replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}
function pct(x) { return `${(x * 100).toFixed(1)}%`; }
function showAlert(msg) { alertBar.textContent = msg; alertBar.classList.remove("hidden"); }
function clearAlert() { alertBar.classList.add("hidden"); }

function setCanvas(canvas) {
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);
  return { ctx, w: rect.width, h: rect.height };
}

/* ---------------- charts ---------------- */

function viridis(t) {
  // compact 5-stop approximation of the viridis colormap
  const stops = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
  const p = Math.min(0.9999, Math.max(0, t)) * (stops.length - 1);
  const i = Math.floor(p), f = p - i;
  const a = stops[i], b = stops[i + 1];
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * f)},${Math.round(a[1] + (b[1] - a[1]) * f)},${Math.round(a[2] + (b[2] - a[2]) * f)})`;
}

function drawHeatmap(view) {
  const canvas = $("heatCanvas");
  const { ctx, w, h } = setCanvas(canvas);
  const rows = view.heatmap.length;            // time bins
  const cols = view.heatmap[0].length;         // subcarriers
  const padL = 44, padB = 24, padT = 8, padR = 10;
  const pw = w - padL - padR, ph = h - padB - padT;
  const cw = pw / rows, ch = ph / cols;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      ctx.fillStyle = viridis(view.heatmap[r][c] / 255);
      // subcarrier 0 at the bottom
      ctx.fillRect(padL + r * cw, padT + ph - (c + 1) * ch, cw + 0.6, ch + 0.6);
    }
  }
  ctx.strokeStyle = COLORS.axis; ctx.strokeRect(padL, padT, pw, ph);
  ctx.fillStyle = COLORS.text; ctx.font = "11px Segoe UI, sans-serif";
  ctx.textAlign = "right";
  [0, Math.floor(cols / 2), cols - 1].forEach((c) => {
    ctx.fillText(String(c), padL - 6, padT + ph - (c + 0.5) * ch + 4);
  });
  ctx.textAlign = "center";
  ctx.fillText(`time → (${view.readings} readings)`, padL + pw / 2, h - 6);
  ctx.save();
  ctx.translate(12, padT + ph / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillText("subcarrier", 0, 0);
  ctx.restore();
}

function drawLine(canvasId, values, color) {
  const { ctx, w, h } = setCanvas($(canvasId));
  const padL = 40, padB = 16, padT = 8, padR = 8;
  const pw = w - padL - padR, ph = h - padB - padT;
  let lo = Math.min(...values), hi = Math.max(...values);
  if (hi - lo < 1e-9) { hi = lo + 1; }
  const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
  ctx.strokeStyle = COLORS.grid; ctx.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const y = padT + (ph * i) / 3;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
  }
  ctx.fillStyle = COLORS.text; ctx.font = "10px Segoe UI, sans-serif"; ctx.textAlign = "right";
  [hi, (hi + lo) / 2, lo].forEach((v, i) => {
    const y = padT + (ph * i) / 2;
    ctx.fillText(Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2), padL - 4, y + 3);
  });
  ctx.strokeStyle = color; ctx.lineWidth = 1.4; ctx.beginPath();
  values.forEach((v, i) => {
    const x = padL + (pw * i) / Math.max(1, values.length - 1);
    const y = padT + ph - ((v - lo) / (hi - lo)) * ph;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

function drawBlocks(values, median) {
  const { ctx, w, h } = setCanvas($("blockCanvas"));
  const padL = 40, padB = 16, padT = 8, padR = 8;
  const pw = w - padL - padR, ph = h - padB - padT;
  const hi = Math.max(...values, median) * 1.1 || 1;
  const bw = pw / values.length;
  values.forEach((v, i) => {
    ctx.fillStyle = v > median ? COLORS.barHigh : COLORS.bar;
    const bh = (v / hi) * ph;
    ctx.fillRect(padL + i * bw, padT + ph - bh, Math.max(1, bw - 0.6), bh);
  });
  const my = padT + ph - (median / hi) * ph;
  ctx.strokeStyle = COLORS.median; ctx.setLineDash([4, 3]); ctx.beginPath();
  ctx.moveTo(padL, my); ctx.lineTo(padL + pw, my); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = COLORS.text; ctx.font = "10px Segoe UI, sans-serif"; ctx.textAlign = "right";
  ctx.fillText(hi.toFixed(0), padL - 4, padT + 8);
  ctx.fillText("0", padL - 4, padT + ph);
}

function clearCharts() {
  ["heatCanvas", "ampCanvas", "phaseCanvas", "blockCanvas"].forEach((id) => setCanvas($(id)));
}

/* ---------------- render ---------------- */

function setKpi(valueId, meterId, subId, text, conf, subText, state) {
  $(valueId).textContent = text;
  $(meterId).style.width = `${Math.round(conf * 100)}%`;
  $(subId).textContent = subText;
  const card = $(valueId).closest(".kpi");
  card.classList.remove("alert", "warn");
  if (state) card.classList.add(state);
}

let lastView = null;

function render(data) {
  const level = data.risk_level;
  const verdict = $("verdict");
  verdict.className = "verdict " + level.toLowerCase();
  $("verdictLevel").textContent = level;
  $("verdictSub").textContent = `${data.scenario.id} · ${new Date().toLocaleTimeString()}`;

  const c = data.csi;
  const present = c.presence.label === "present";
  setKpi("kPresence", "mPresence", "sPresence", titleCase(c.presence.label), c.presence.confidence,
    `${pct(c.presence.confidence)} confidence`, present ? "warn" : null);
  setKpi("kMovement", "mMovement", "sMovement", titleCase(c.movement.label), c.movement.confidence,
    `${pct(c.movement.confidence)} confidence`, null);
  setKpi("kMachine", "mMachine", "sMachine", titleCase(c.machine_onoff.label), c.machine_onoff.confidence,
    `${pct(c.machine_onoff.confidence)} confidence`, null);

  const smoke = data.vision.smoke, fire = data.vision.fire;
  setKpi("kSmoke", "mSmoke", "sSmoke", smoke >= 0.25 ? "Detected" : "Clear", smoke,
    smoke >= 0.25 ? `${pct(smoke)} confidence` : "below 25 % cutoff", smoke >= 0.7 ? "alert" : smoke >= 0.3 ? "warn" : null);
  setKpi("kFire", "mFire", "sFire", fire >= 0.25 ? "Detected" : "Clear", fire,
    fire >= 0.25 ? `${pct(fire)} confidence` : "below 25 % cutoff", fire >= 0.6 ? "alert" : fire >= 0.2 ? "warn" : null);

  // camera
  $("cameraImage").src = data.image_data_url;
  $("cameraImage").classList.remove("hidden");
  $("camPlaceholder").classList.add("hidden");
  $("camTag").textContent = data.scenario.image_file;
  $("detChips").innerHTML = data.vision.detections.length
    ? data.vision.detections.map((d) => `<span class="chip ${d.class}">${titleCase(d.class)} ${pct(d.confidence)}</span>`).join("")
    : `<span class="chip">No smoke or fire detected</span>`;
  $("detTable").querySelector("tbody").innerHTML = data.vision.detections.length
    ? data.vision.detections.map((d) =>
        `<tr><td>${titleCase(d.class)}</td><td>${pct(d.confidence)}</td><td>${d.box.map((v) => Math.round(v)).join(", ")}</td></tr>`).join("")
    : `<tr><td colspan="3" class="muted">No detections above the 25 % cutoff</td></tr>`;

  // CSI
  const v = data.csi_view;
  lastView = v;
  $("csiTag").textContent = `${data.scenario.csi_file} · ${v.readings} readings × ${v.subcarriers} subcarriers · ${v.blocks} blocks`;
  drawHeatmap(v);
  drawLine("ampCanvas", v.amp_series, COLORS.amp);
  drawLine("phaseCanvas", v.phase_series, COLORS.phase);
  drawBlocks(v.block_series, v.block_median);

  // reasoning
  const cls = level.toLowerCase();
  $("reasonsList").innerHTML = data.reasons.map((r) => `<li class="${cls}">${r}</li>`).join("");

  $("elapsed").textContent = `Last run ${data.elapsed_ms} ms`;
  addHistory(data);
}

function addHistory(data) {
  const tbody = $("historyTable").querySelector("tbody");
  const row = document.createElement("tr");
  row.innerHTML = `<td>${new Date().toLocaleTimeString()}</td><td>${data.scenario.id}</td><td class="v-${data.risk_level.toLowerCase()}">${data.risk_level}</td>`;
  tbody.prepend(row);
  while (tbody.rows.length > 8) tbody.deleteRow(-1);
}

/* ---------------- actions ---------------- */

function updateScenarioDetail() {
  const s = scenarios.find((x) => x.id === scenarioSelect.value);
  if (!s) return;
  $("detCsi").textContent = s.csi_file;
  $("detImg").textContent = s.image_file;
  $("scenarioThumb").src = s.image_url;
}

async function runInspection() {
  if (running || !scenarioSelect.value) return;
  running = true; runBtn.disabled = true; runBtn.textContent = "Running…";
  clearAlert();
  try {
    const res = await fetch("/api/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scenario_id: scenarioSelect.value }),
    });
    const data = await res.json();
    if (!res.ok) { showAlert(data.error || "Inspection failed"); return; }
    render(data);
    $("pillCsi").classList.add("online"); $("pillCsiState").textContent = "ONLINE";
    $("pillVision").classList.add("online"); $("pillVisionState").textContent = "ONLINE";
  } catch (err) {
    showAlert("Could not reach the server: " + err.message);
  } finally {
    running = false; runBtn.disabled = false; runBtn.textContent = "Run inspection";
  }
}

async function loadScenarios() {
  try {
    const res = await fetch("/api/scenarios");
    const data = await res.json();
    scenarios = data.scenarios || [];
    if (!scenarios.length) {
      showAlert(data.hint || "No scenarios found.");
      return;
    }
    scenarioSelect.innerHTML = scenarios.map((s) => `<option value="${s.id}">${s.label}</option>`).join("");
    updateScenarioDetail();
    runInspection();               // first scenario runs on load
  } catch (err) {
    showAlert("Could not load scenarios: " + err.message);
  }
}

scenarioSelect.addEventListener("change", () => { updateScenarioDetail(); runInspection(); });
runBtn.addEventListener("click", runInspection);

$("autoCycle").addEventListener("change", (e) => {
  clearInterval(cycleTimer);
  if (e.target.checked) {
    cycleTimer = setInterval(() => {
      const i = scenarios.findIndex((s) => s.id === scenarioSelect.value);
      scenarioSelect.value = scenarios[(i + 1) % scenarios.length].id;
      updateScenarioDetail();
      runInspection();
    }, 10000);
  }
});

window.addEventListener("resize", () => {
  if (lastView) {
    drawHeatmap(lastView);
    drawLine("ampCanvas", lastView.amp_series, COLORS.amp);
    drawLine("phaseCanvas", lastView.phase_series, COLORS.phase);
    drawBlocks(lastView.block_series, lastView.block_median);
  }
});

setInterval(() => { $("clock").textContent = new Date().toLocaleTimeString(); }, 1000);
$("clock").textContent = new Date().toLocaleTimeString();
clearCharts();
loadScenarios();