"""
app.py

Agentic Sentinel -- monitoring console (Flask backend, localhost only).

Each "scenario" pairs ONE CSI recording with ONE camera image. Picking a
scenario runs the real pipeline (CSI models + YOLO + risk classifier)
and returns everything the console shows: the fused verdict and its
reasons, the three CSI results, the YOLO detections drawn on the image,
and the CSI data itself (amplitude heatmap, amplitude trace, phase trace
and per-block motion energy).

Place this whole folder as: src/core/
  src/core/app.py
  src/core/build_scenarios.py      <-- run once to create scenarios.json
  src/core/scenarios.json          <-- created by build_scenarios.py
  src/core/templates/index.html
  src/core/static/style.css
  src/core/static/script.js
  src/core/static/scenarios/       <-- created by build_scenarios.py

One-time setup (from the project root, env active):
    pip install flask
    python src/core/build_scenarios.py        # picks ~15 matched scenarios

Run:
    python src/core/app.py
Open http://127.0.0.1:5000
"""

import base64
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io
from flask import Flask, jsonify, render_template, request

# ---------------------------------------------------------------------
# Paths -- resolved relative to THIS file (lives in <project>/src/core/).
# ---------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent
SRC_DIR = THIS_DIR.parent
PROJECT_ROOT = SRC_DIR.parent
AGENTIC_LAYER_DIR = SRC_DIR / "agentic_layer"
CSI_PILLAR_DIR = SRC_DIR / "csi_pillar"
VISION_PILLAR_DIR = SRC_DIR / "vision_pillar"
MC3_DIR = CSI_PILLAR_DIR / "data" / "mc3"
SCENARIOS_JSON = THIS_DIR / "scenarios.json"
SCENARIO_IMAGES_DIR = THIS_DIR / "static" / "scenarios"

sys.path.insert(0, str(CSI_PILLAR_DIR))
sys.path.insert(0, str(VISION_PILLAR_DIR))
sys.path.insert(0, str(AGENTIC_LAYER_DIR))

from predict_csi_unified import CSISensor, MODEL_PATHS as CSI_MODEL_FILENAMES, preprocess  # noqa: E402
from risk_classifier import classify_risk  # noqa: E402

BLOCK_SIZE = 25

app = Flask(__name__)

_sensor = None
_vision_model = None


# ---------------------------------------------------------------------
# Lazy model loading (page opens instantly; models load on first run)
# ---------------------------------------------------------------------

def get_sensor():
    global _sensor
    if _sensor is None:
        absolute_model_paths = {
            task: str(CSI_PILLAR_DIR / filename) for task, filename in CSI_MODEL_FILENAMES.items()
        }
        _sensor = CSISensor(model_paths=absolute_model_paths)
    return _sensor


def get_vision_model():
    global _vision_model
    if _vision_model is None:
        from ultralytics import YOLO
        import predict as vision_module
        _vision_model = YOLO(vision_module.MODEL_PATH)
    return _vision_model


def load_scenarios():
    if not SCENARIOS_JSON.exists():
        return []
    import json
    with open(SCENARIOS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------
# Vision: confidences + annotated image
# ---------------------------------------------------------------------

def run_vision(model, image_path):
    """Returns (confidences, detections, annotated_jpeg_data_url)."""
    import cv2

    results = model.predict(source=str(image_path), device="cpu", conf=0.25, verbose=False)
    result = results[0]

    confidence = {"smoke": 0.0, "fire": 0.0}
    detections = []
    for cls, conf, box in zip(result.boxes.cls, result.boxes.conf, result.boxes.xyxy):
        class_id = int(cls)
        score = float(conf)
        name = "smoke" if class_id == 0 else "fire" if class_id == 1 else str(class_id)
        if class_id == 0:
            confidence["smoke"] = max(confidence["smoke"], score)
        elif class_id == 1:
            confidence["fire"] = max(confidence["fire"], score)
        detections.append({
            "class": name,
            "confidence": round(score, 3),
            "box": [round(float(v), 1) for v in box.tolist()],
        })

    annotated = result.plot()  # BGR image with boxes drawn
    height, width = annotated.shape[:2]
    if width > 960:
        scale = 960 / width
        annotated = cv2.resize(annotated, (960, int(height * scale)))
    ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    data_url = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")
    return confidence, detections, data_url


# ---------------------------------------------------------------------
# CSI: the data panels
# ---------------------------------------------------------------------

def bin_mean(arr, n_bins):
    """Average consecutive rows so a long recording fits n_bins points."""
    if len(arr) <= n_bins:
        return arr
    groups = np.array_split(np.arange(len(arr)), n_bins)
    return np.stack([arr[g].mean(axis=0) for g in groups])


def build_csi_view(csi):
    amplitude, phase = preprocess(csi)
    n_readings, n_subcarriers = amplitude.shape

    # Heatmap: time x subcarrier, scaled 0-255 on the 2nd-98th percentile.
    heat = bin_mean(amplitude, 120)
    lo, hi = np.percentile(heat, 2), np.percentile(heat, 98)
    heat_norm = np.clip((heat - lo) / (hi - lo + 1e-9), 0, 1)
    heatmap = (heat_norm * 255).astype(int).tolist()

    # Mean amplitude over subcarriers, per reading.
    amp_series = bin_mean(amplitude.mean(axis=1), 300)

    # Cleaned phase of the middle subcarrier.
    phase_series = bin_mean(phase[:, n_subcarriers // 2], 300)

    # Motion energy per 25-reading block (the quantity behind the movement label).
    n_blocks = n_readings // BLOCK_SIZE
    block_var = np.zeros(n_blocks, dtype=np.float32)
    for b in range(n_blocks):
        s, e = b * BLOCK_SIZE, (b + 1) * BLOCK_SIZE
        block_var[b] = np.var(amplitude[s:e, :], axis=0).mean()
    median_var = float(np.median(block_var)) if n_blocks else 0.0
    block_series = bin_mean(block_var, 160) if n_blocks else block_var

    return {
        "readings": int(n_readings),
        "subcarriers": int(n_subcarriers),
        "blocks": int(n_blocks),
        "heatmap": heatmap,
        "amp_series": [round(float(v), 2) for v in np.atleast_1d(amp_series)],
        "phase_series": [round(float(v), 3) for v in np.atleast_1d(phase_series)],
        "block_series": [round(float(v), 2) for v in np.atleast_1d(block_series)],
        "block_median": round(median_var, 2),
    }


# ---------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/scenarios")
def api_scenarios():
    scenarios = load_scenarios()
    if not scenarios:
        return jsonify({
            "scenarios": [],
            "hint": "No scenarios yet. Run: python src/core/build_scenarios.py",
        })
    public = []
    for s in scenarios:
        public.append({
            "id": s["id"],
            "label": s["label"],
            "csi_file": s["csi_file"],
            "image_file": s["image_file"],
            "image_url": f"/static/scenarios/{s['image_file']}",
        })
    return jsonify({"scenarios": public})


@app.route("/api/status")
def api_status():
    return jsonify({
        "csi_loaded": _sensor is not None,
        "vision_loaded": _vision_model is not None,
        "scenario_count": len(load_scenarios()),
    })


@app.route("/api/inspect", methods=["POST"])
def api_inspect():
    payload = request.get_json(silent=True) or {}
    scenario_id = payload.get("scenario_id")
    scenario = next((s for s in load_scenarios() if s["id"] == scenario_id), None)
    if scenario is None:
        return jsonify({"error": "Unknown scenario"}), 400

    csi_path = MC3_DIR / scenario["csi_file"]
    image_path = SCENARIO_IMAGES_DIR / scenario["image_file"]
    if not csi_path.exists():
        return jsonify({"error": f"CSI file not found: {scenario['csi_file']}"}), 400
    if not image_path.exists():
        return jsonify({"error": f"Image not found: {scenario['image_file']}"}), 400

    try:
        started = time.time()
        sensor = get_sensor()
        vision_model = get_vision_model()

        data = scipy.io.loadmat(str(csi_path), squeeze_me=True, struct_as_record=False)
        csi = data["CSI"]

        csi_result = sensor.predict_from_array(csi)
        vision_conf, detections, image_data_url = run_vision(vision_model, image_path)
        risk_level, reasons = classify_risk(
            csi_result,
            {"smoke_confidence": vision_conf["smoke"], "fire_confidence": vision_conf["fire"]},
        )
        csi_view = build_csi_view(csi)

        return jsonify({
            "scenario": {
                "id": scenario["id"],
                "label": scenario["label"],
                "csi_file": scenario["csi_file"],
                "image_file": scenario["image_file"],
            },
            "risk_level": risk_level,
            "reasons": reasons,
            "csi": csi_result,
            "vision": {
                "smoke": vision_conf["smoke"],
                "fire": vision_conf["fire"],
                "detections": detections,
            },
            "image_data_url": image_data_url,
            "csi_view": csi_view,
            "elapsed_ms": int((time.time() - started) * 1000),
        })
    except Exception as e:  # shown in the console's alert bar
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("\nAgentic Sentinel console starting ...")
    print("Open http://127.0.0.1:5000 in your browser\n")
    app.run(host="127.0.0.1", port=5000, debug=os.environ.get("FLASK_DEBUG") == "1")