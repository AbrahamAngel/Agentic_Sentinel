"""
risk_classifier.py

The hardcoded fusion layer: combines CSI pillar confidence scores
(presence, movement, machine on/off) with Vision pillar confidence
scores (smoke, fire) into one overall risk level.

This is explicitly a RULE-BASED, hardcoded stand-in for what would
eventually become a learned Risk-Analyzer agent, once real paired
camera+CSI data exists to train one.

Since vision_pillar/predict.py is an interactive script (prompts for
an image path via input()), this calls it via subprocess and parses
its printed output -- no need to modify the teammate's file at all.

Place this file in: src/agentic_layer/risk_classifier.py

Usage (can be run from ANY directory, since all paths below are
resolved relative to this script's own location, not the current
working directory):

    python risk_classifier.py --csi_file "path/to/some_file.mat_or_npz" --image "path/to/image.jpg"
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------
# Path setup -- resolved relative to THIS file, so it works no matter
# which directory you launch the script from.
#
# Expected layout:
#   <project_root>/src/agentic_layer/risk_classifier.py   <-- this file
#   <project_root>/src/csi_pillar/predict_csi_unified.py
#   <project_root>/src/vision_pillar/predict.py
# ---------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent          # .../src/agentic_layer
PROJECT_ROOT = THIS_DIR.parent.parent                # .../ (project root)
CSI_PILLAR_DIR = PROJECT_ROOT / "src" / "csi_pillar"
VISION_SCRIPT_PATH = PROJECT_ROOT / "src" / "vision_pillar" / "predict.py"

# Make predict_csi_unified.py importable regardless of cwd.
sys.path.insert(0, str(CSI_PILLAR_DIR))

from predict_csi_unified import CSISensor, MODEL_PATHS as CSI_MODEL_FILENAMES  # noqa: E402

# predict_csi_unified.py's own MODEL_PATHS are bare filenames (resolved
# relative to the current working directory when Keras loads them) --
# rebuild them as absolute paths here so this script works no matter
# which directory you launch it from, not just from inside src/csi_pillar/.
ABSOLUTE_CSI_MODEL_PATHS = {
    task: str(CSI_PILLAR_DIR / filename) for task, filename in CSI_MODEL_FILENAMES.items()
}


def run_vision_pillar(image_path, vision_script_path=None):
    if vision_script_path is None:
        vision_script_path = str(VISION_SCRIPT_PATH)

    process = subprocess.run(
        [sys.executable, vision_script_path],
        input=f"{image_path}\n",
        capture_output=True,
        text=True,
    )
    output = process.stdout
    smoke_match = re.search(r"Smoke confidence:\s*([\d.]+)", output)
    fire_match = re.search(r"Fire confidence:\s*([\d.]+)", output)
    if smoke_match is None or fire_match is None:
        print("WARNING: could not parse vision pillar output. Raw output was:")
        print(output)
        print(process.stderr)
        raise RuntimeError("Failed to get smoke/fire confidence from vision pillar")
    return {
        "smoke_confidence": float(smoke_match.group(1)),
        "fire_confidence": float(fire_match.group(1)),
    }


def classify_risk(csi_result, vision_result):
    smoke = vision_result["smoke_confidence"]
    fire = vision_result["fire_confidence"]
    presence_label = csi_result["presence"]["label"]
    movement_label = csi_result["movement"]["label"]
    machine_label = csi_result["machine_onoff"]["label"]
    reasons = []

    # Tier 1: DANGER
    if fire > 0.6:
        reasons.append(f"Fire detected with high confidence ({fire:.2f})")
    if smoke > 0.7:
        reasons.append(f"Heavy smoke detected ({smoke:.2f})")
    if presence_label == "present" and movement_label == "stationary" and (smoke > 0.3 or fire > 0.2):
        reasons.append(
            f"Person present but stationary ({csi_result['movement']['confidence']:.2f}) "
            f"near possible hazard signs (smoke={smoke:.2f}, fire={fire:.2f}) -- possible distress"
        )
    if reasons:
        return "DANGER", reasons

    # Tier 2: CAUTION
    if machine_label == "on" and presence_label == "no_person":
        reasons.append(
            f"Machine running unattended (machine confidence={csi_result['machine_onoff']['confidence']:.2f}, "
            f"no person present) -- potential electrical/mechanical hazard precursor"
        )
    if 0.3 <= smoke <= 0.7:
        reasons.append(f"Moderate smoke signal detected ({smoke:.2f}) -- monitor closely")
    if 0.2 <= fire <= 0.6:
        reasons.append(f"Low-to-moderate fire signal detected ({fire:.2f}) -- monitor closely")
    if reasons:
        return "CAUTION", reasons

    # Tier 3: SAFE
    reasons.append("No hazard indicators detected above threshold")
    return "SAFE", reasons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csi_file", required=True, help="Path to a CSI data file (.mat or .npz, whichever predict_csi_unified.py expects)")
    parser.add_argument("--image", required=True, help="Path to a camera image file")
    parser.add_argument("--save_json", default=None, help="Optional path to save the combined result as JSON")
    args = parser.parse_args()

    print("Running CSI pillar ...")
    sensor = CSISensor(model_paths=ABSOLUTE_CSI_MODEL_PATHS)
    csi_result = sensor.predict_from_file(args.csi_file)

    print("\nRunning Vision pillar ...")
    vision_result = run_vision_pillar(args.image)

    print("\nClassifying risk ...")
    risk_level, reasons = classify_risk(csi_result, vision_result)

    combined = {
        "risk_level": risk_level,
        "reasons": reasons,
        "csi": csi_result,
        "vision": vision_result,
    }

    print(f"\n{'=' * 50}")
    print(f"OVERALL RISK LEVEL: {risk_level}")
    print(f"{'=' * 50}")
    for r in reasons:
        print(f"  - {r}")

    print("\n--- CSI Pillar ---")
    for task, info in csi_result.items():
        print(f"  {task}: {info['label']} (confidence={info['confidence']})")

    print("\n--- Vision Pillar ---")
    print(f"  smoke: {vision_result['smoke_confidence']}")
    print(f"  fire:  {vision_result['fire_confidence']}")

    if args.save_json:
        with open(args.save_json, "w") as f:
            json.dump(combined, f, indent=2)
        print(f"\nSaved combined result to {args.save_json}")


if __name__ == "__main__":
    main()