const csiSelect = document.getElementById("csiSelect");
const imageSelect = document.getElementById("imageSelect");
const uploadInput = document.getElementById("uploadInput");
const runBtn = document.getElementById("runBtn");
const errorMsg = document.getElementById("errorMsg");

const emptyState = document.getElementById("emptyState");
const loadingState = document.getElementById("loadingState");
const results = document.getElementById("results");

function titleCase(s) {
  return s.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
}

function setGauge(id, valuePct, color) {
  const gauge = document.getElementById(id);
  gauge.style.setProperty("--pct", valuePct);
  gauge.style.setProperty("--color", color);
}

async function loadFiles() {
  try {
    const res = await fetch("/api/files");
    const data = await res.json();
    csiSelect.innerHTML = data.csi_files.map(f => `<option value="${f}">${f}</option>`).join("");
    imageSelect.innerHTML = data.image_files.map(f => `<option value="${f}">${f}</option>`).join("");
    if (data.csi_files.length === 0) {
      errorMsg.textContent = "No CSI .mat files found in data/mc3/.";
    }
    if (data.image_files.length === 0) {
      errorMsg.textContent += " No images found in dataset/test/images/.";
    }
  } catch (err) {
    errorMsg.textContent = "Could not reach the server: " + err.message;
  }
}

runBtn.addEventListener("click", async () => {
  errorMsg.textContent = "";
  const csiFile = csiSelect.value;
  const imageFile = imageSelect.value;
  const uploaded = uploadInput.files[0];

  if (!csiFile) {
    errorMsg.textContent = "Please select a CSI recording.";
    return;
  }
  if (!imageFile && !uploaded) {
    errorMsg.textContent = "Please select or upload an image.";
    return;
  }

  emptyState.classList.add("hidden");
  results.classList.add("hidden");
  loadingState.classList.remove("hidden");
  runBtn.disabled = true;

  const formData = new FormData();
  formData.append("csi_file", csiFile);
  if (uploaded) {
    formData.append("uploaded_image", uploaded);
  } else {
    formData.append("image_file", imageFile);
  }

  try {
    const res = await fetch("/api/inspect", { method: "POST", body: formData });
    const data = await res.json();

    loadingState.classList.add("hidden");
    runBtn.disabled = false;

    if (!res.ok) {
      errorMsg.textContent = data.error || "Something went wrong.";
      emptyState.classList.remove("hidden");
      return;
    }

    results.classList.remove("hidden");

    const banner = document.getElementById("riskBanner");
    banner.className = "risk-banner " + data.risk_level.toLowerCase();
    const icons = { SAFE: "✅", CAUTION: "⚠️", DANGER: "🔥" };
    document.getElementById("riskText").textContent =
      `${icons[data.risk_level] || ""} RISK LEVEL: ${data.risk_level}`;

    const reasonsList = document.getElementById("reasonsList");
    reasonsList.innerHTML = data.reasons.map(r => `<li>${r}</li>`).join("");

    document.getElementById("presenceValue").textContent = titleCase(data.csi.presence.label);
    document.getElementById("presenceConf").textContent =
      `${(data.csi.presence.confidence * 100).toFixed(1)}% confidence`;

    document.getElementById("movementValue").textContent = titleCase(data.csi.movement.label);
    document.getElementById("movementConf").textContent =
      `${(data.csi.movement.confidence * 100).toFixed(1)}% confidence`;

    document.getElementById("machineValue").textContent = titleCase(data.csi.machine_onoff.label);
    document.getElementById("machineConf").textContent =
      `${(data.csi.machine_onoff.confidence * 100).toFixed(1)}% confidence`;

    const smokePct = Math.round(data.vision.smoke * 100);
    const firePct = Math.round(data.vision.fire * 100);
    setGauge("smokeGauge", smokePct, "#757575");
    setGauge("fireGauge", firePct, "#e65100");
    document.getElementById("smokeValue").textContent = `${smokePct}%`;
    document.getElementById("fireValue").textContent = `${firePct}%`;

    document.getElementById("cameraImage").src = data.image_data_url;
    document.getElementById("timestamp").textContent =
      `Inspection completed at ${new Date().toLocaleString()} · CSI file: ${csiFile}`;

  } catch (err) {
    loadingState.classList.add("hidden");
    emptyState.classList.remove("hidden");
    runBtn.disabled = false;
    errorMsg.textContent = "Request failed: " + err.message;
  }
});

loadFiles();