"""
build_scenarios.py

Creates the dashboard's scenario list: ~15 matched CSI-file + image
pairs that cover SAFE, CAUTION and DANGER, so the dropdown stays short
and every entry shows an image that fits its CSI recording.

How it works:
  1. Runs the CSI models once on up to --max_csi recordings.
  2. Runs YOLO once on up to --max_images test images (half of them
     images that actually contain smoke or fire, found through the
     YOLO label files, so DANGER cases exist).
  3. Tries every CSI x image pair through classify_risk, then picks a
     balanced, varied set (each image used once, each CSI file at most
     3 times).
  4. Copies the chosen images to static/scenarios/ and writes
     scenarios.json.

Note: there is no recording where a camera and a WiFi receiver captured
the same moment, so each pair is a demo scenario built from two separate
datasets. The console says so in its footer.

Run once from anywhere:
    python src/core/build_scenarios.py
    python src/core/build_scenarios.py --n 15 --max_csi 40 --max_images 160
"""

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import scipy.io

THIS_DIR = Path(__file__).resolve().parent
SRC_DIR = THIS_DIR.parent
PROJECT_ROOT = SRC_DIR.parent
AGENTIC_LAYER_DIR = SRC_DIR / "agentic_layer"
CSI_PILLAR_DIR = SRC_DIR / "csi_pillar"
VISION_PILLAR_DIR = SRC_DIR / "vision_pillar"
MC3_DIR = CSI_PILLAR_DIR / "data" / "mc3"
TEST_IMAGES_DIR = SRC_DIR / "dataset" / "test" / "images"
TEST_LABELS_DIR = SRC_DIR / "dataset" / "test" / "labels"
OUT_JSON = THIS_DIR / "scenarios.json"
OUT_IMAGES = THIS_DIR / "static" / "scenarios"

sys.path.insert(0, str(CSI_PILLAR_DIR))
sys.path.insert(0, str(VISION_PILLAR_DIR))
sys.path.insert(0, str(AGENTIC_LAYER_DIR))

from predict_csi_unified import CSISensor, MODEL_PATHS as CSI_MODEL_FILENAMES  # noqa: E402
from risk_classifier import classify_risk  # noqa: E402


def has_hazard_label(image_path):
    label_path = TEST_LABELS_DIR / (image_path.stem + ".txt")
    return label_path.exists() and label_path.read_text().strip() != ""


def describe(csi, vision):
    present = csi["presence"]["label"] == "present"
    movement = csi["movement"]["label"]
    machine = csi["machine_onoff"]["label"]
    parts = []
    parts.append("Person present" if present else "Nobody present")
    if present:
        parts[-1] += f", {movement}"
    parts.append(f"machine {machine}")
    if vision["fire"] >= 0.25:
        parts.append("fire visible")
    elif vision["smoke"] >= 0.25:
        parts.append("smoke visible")
    else:
        parts.append("scene clear")
    return " · ".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=15, help="Number of scenarios to create")
    parser.add_argument("--max_csi", type=int, default=40)
    parser.add_argument("--max_images", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)

    # --- CSI pillar on a sample of recordings ---
    print("Loading CSI models ...")
    sensor = CSISensor(model_paths={t: str(CSI_PILLAR_DIR / f) for t, f in CSI_MODEL_FILENAMES.items()})
    csi_files = sorted(MC3_DIR.glob("*.mat"))
    random.shuffle(csi_files)
    csi_files = csi_files[:args.max_csi]

    csi_results = []
    for i, f in enumerate(csi_files, start=1):
        try:
            data = scipy.io.loadmat(str(f), squeeze_me=True, struct_as_record=False)
            csi_results.append((f.name, sensor.predict_from_array(data["CSI"])))
        except Exception as e:
            print(f"  skipped {f.name}: {e}")
        if i % 10 == 0:
            print(f"  CSI {i}/{len(csi_files)}")
    print(f"CSI results: {len(csi_results)}\n")

    # --- Vision on a sample of images (half with real smoke/fire) ---
    print("Loading YOLO ...")
    from ultralytics import YOLO
    import predict as vision_module
    model = YOLO(vision_module.MODEL_PATH)

    all_images = sorted(p for p in TEST_IMAGES_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    hazard_images = [p for p in all_images if has_hazard_label(p)]
    clear_images = [p for p in all_images if not has_hazard_label(p)]
    random.shuffle(hazard_images)
    random.shuffle(clear_images)
    half = args.max_images // 2
    images = hazard_images[:half] + clear_images[:half]

    vision_results = []
    for i, img in enumerate(images, start=1):
        r = model.predict(source=str(img), device="cpu", conf=0.25, verbose=False)[0]
        conf = {"smoke": 0.0, "fire": 0.0}
        for cls, c in zip(r.boxes.cls, r.boxes.conf):
            key = "smoke" if int(cls) == 0 else "fire" if int(cls) == 1 else None
            if key:
                conf[key] = max(conf[key], float(c))
        vision_results.append((img, conf))
        if i % 20 == 0:
            print(f"  YOLO {i}/{len(images)}")
    print(f"Vision results: {len(vision_results)}\n")

    if not csi_results or not vision_results:
        print("Not enough data to build scenarios.")
        return

    # --- Score every pair, bucket by verdict ---
    buckets = {"DANGER": [], "CAUTION": [], "SAFE": []}
    for csi_name, csi in csi_results:
        for img, vis in vision_results:
            tier, reasons = classify_risk(
                csi, {"smoke_confidence": vis["smoke"], "fire_confidence": vis["fire"]}
            )
            buckets[tier].append((csi_name, csi, img, vis, tier, reasons))
    for tier in buckets:
        random.shuffle(buckets[tier])
        print(f"  candidate pairs {tier}: {len(buckets[tier])}")

    # --- Pick a balanced, varied set ---
    per_tier = {"DANGER": args.n // 3, "CAUTION": args.n // 3}
    per_tier["SAFE"] = args.n - per_tier["DANGER"] - per_tier["CAUTION"]

    chosen, used_images, csi_use = [], set(), {}

    def take(tier, count):
        seen_reasons = set()
        # first pass prefers a new reason; second pass fills the rest
        for prefer_new in (True, False):
            for item in buckets[tier]:
                if count <= 0:
                    return
                csi_name, csi, img, vis, t, reasons = item
                key = reasons[0].split("(")[0].strip() if reasons else ""
                if img.name in used_images or csi_use.get(csi_name, 0) >= 3:
                    continue
                if prefer_new and key in seen_reasons:
                    continue
                chosen.append(item)
                used_images.add(img.name)
                csi_use[csi_name] = csi_use.get(csi_name, 0) + 1
                seen_reasons.add(key)
                count -= 1

    for tier in ("DANGER", "CAUTION", "SAFE"):
        take(tier, per_tier[tier])

    # Top up from any tier if one ran short.
    short = args.n - len(chosen)
    for tier in ("CAUTION", "SAFE", "DANGER"):
        if short > 0:
            before = len(chosen)
            take(tier, short)
            short -= len(chosen) - before

    # Order: SAFE, CAUTION, DANGER so the dropdown reads low to high.
    order = {"SAFE": 0, "CAUTION": 1, "DANGER": 2}
    chosen.sort(key=lambda x: order[x[4]])

    OUT_IMAGES.mkdir(parents=True, exist_ok=True)
    scenarios = []
    for i, (csi_name, csi, img, vis, tier, reasons) in enumerate(chosen, start=1):
        shutil.copy2(img, OUT_IMAGES / img.name)
        scenarios.append({
            "id": f"S{i:02d}",
            "label": f"S{i:02d} · {describe(csi, vis)}",
            "csi_file": csi_name,
            "image_file": img.name,
            "build_time_verdict": tier,
        })

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(scenarios, f, indent=2)

    print(f"\nWrote {len(scenarios)} scenarios to {OUT_JSON}")
    for s in scenarios:
        print(f"  {s['id']}  {s['build_time_verdict']:8s}  {s['csi_file']}  +  {s['image_file']}")


if __name__ == "__main__":
    main()