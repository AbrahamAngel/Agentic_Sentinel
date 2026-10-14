"""
app.py

Agentic Sentinel -- live monitoring dashboard (Flask backend).

Runs the real fused pipeline (CSI pillar + vision pillar + hardcoded
risk classifier) interactively from a web page: pick a CSI recording
and a camera image, click "Run Inspection", and see the fused
SAFE / CAUTION / DANGER verdict, presence/movement/machine status, and
smoke/fire confidence gauges update live.

Place this whole folder as: src/agentic_layer/webapp/
  src/agentic_layer/webapp/app.py              <-- this file
  src/agentic_layer/webapp/templates/index.html
  src/agentic_layer/webapp/static/style.css
  src/agentic_layer/webapp/static/script.js

One-time install:
    pip install flask

Run it (from anywhere -- paths are self-locating):
    python src/agentic_layer/webapp/app.py

Then open the printed URL (usually http://127.0.0.1:5000) in any
browser. Leave the terminal window open while demoing.
"""

import base64
import sys
import tempfile
from pathlib import Path

from flask import Flask, render_template, jsonify, request

# ---------------------------------------------------------------------
# Path setup -- resolved relative to THIS file.
#
# Expected layout (this file lives directly under src/core/, one level
# up from src/ reaches the project root; risk_classifier.py still
# lives in src/agentic_layer/):
#   <project_root>/src/core/app.py                        <-- this file
#   <project_root>/src/agentic_layer/risk_classifier.py
#   <project_root>/src/csi_pillar/predict_csi_unified.py
#   <project_root>/src/vision_pillar/predict.py
# ---------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent             # .../src/core
SRC_DIR = THIS_DIR.parent                                # .../src
PROJECT_ROOT = SRC_DIR.parent                            # project root
AGENTIC_LAYER_DIR = SRC_DIR / "agentic_layer"
CSI_PILLAR_DIR = PROJECT_ROOT / "src" / "csi_pillar"
VISION_PILLAR_DIR = PROJECT_ROOT / "src" / "vision_pillar"
MC3_DIR = CSI_PILLAR_DIR / "data" / "mc3"
TEST_IMAGES_DIR = PROJECT_ROOT / "src" / "dataset" / "test" / "images"

sys.path.insert(0, str(CSI_PILLAR_DIR))
sys.path.insert(0, str(VISION_PILLAR_DIR))
sys.path.insert(0, str(AGENTIC_LAYER_DIR))

from predict_csi_unified import CSISensor, MODEL_PATHS as CSI_MODEL_FILENAMES  # noqa: E402
from risk_classifier import classify_risk  # noqa: E402

app = Flask(__name__)

# Loaded lazily, once, on first request -- not at import time, so the
# page comes up instantly even before the heavy models are loaded.
_sensor = None
_vision_model = None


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


def run_vision(model, image_path):
    results = model.predict(source=str(image_path), device="cpu", conf=0.25, verbose=False)
    result = results[0]
    confidence = {"smoke": 0.0, "fire": 0.0}
    for cls, conf in zip(result.boxes.cls, result.boxes.conf):
        class_id = int(cls)
        score = float(conf)
        if class_id == 0:
            confidence["smoke"] = max(confidence["smoke"], score)
        elif class_id == 1:
            confidence["fire"] = max(confidence["fire"], score)
    return confidence


def encode_image_b64(image_bytes, filename):
    ext = Path(filename).suffix.lower().replace(".", "") or "jpeg"
    if ext == "jpg":
        ext = "jpeg"
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:image/{ext};base64,{b64}"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/files")
def api_files():
    csi_files = sorted(p.name for p in MC3_DIR.glob("*.mat")) if MC3_DIR.exists() else []
    image_files = sorted(
        p.name for p in TEST_IMAGES_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    ) if TEST_IMAGES_DIR.exists() else []
    return jsonify({"csi_files": csi_files, "image_files": image_files})


@app.route("/api/inspect", methods=["POST"])
def api_inspect():
    csi_filename = request.form.get("csi_file")
    image_filename = request.form.get("image_file")
    uploaded_file = request.files.get("uploaded_image")

    if not csi_filename:
        return jsonify({"error": "No CSI file selected"}), 400

    csi_path = MC3_DIR / csi_filename
    if not csi_path.exists():
        return jsonify({"error": f"CSI file not found: {csi_filename}"}), 400

    if uploaded_file:
        suffix = Path(uploaded_file.filename).suffix or ".jpg"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        uploaded_file.save(tmp.name)
        image_path = Path(tmp.name)
        image_display_name = uploaded_file.filename
    elif image_filename:
        image_path = TEST_IMAGES_DIR / image_filename
        if not image_path.exists():
            return jsonify({"error": f"Image not found: {image_filename}"}), 400
        image_display_name = image_filename
    else:
        return jsonify({"error": "No image selected or uploaded"}), 400

    try:
        sensor = get_sensor()
        vision_model = get_vision_model()

        csi_result = sensor.predict_from_file(str(csi_path))
        vision_conf = run_vision(vision_model, image_path)
        risk_level, reasons = classify_risk(
            csi_result,
            {"smoke_confidence": vision_conf["smoke"], "fire_confidence": vision_conf["fire"]},
        )

        with open(image_path, "rb") as f:
            image_bytes = f.read()
        image_data_url = encode_image_b64(image_bytes, image_display_name)

        return jsonify({
            "risk_level": risk_level,
            "reasons": reasons,
            "csi": csi_result,
            "vision": vision_conf,
            "image_display_name": image_display_name,
            "image_data_url": image_data_url,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("\nStarting Agentic Sentinel dashboard ...")
    print("Open this URL in your browser: http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)