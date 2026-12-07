"""
evaluate_risk_classifier.py

Focused evaluation of ONLY the fused risk classifier's output -- the
SAFE / CAUTION / DANGER verdict that risk_classifier.py prints -- not
the component CSI/vision model accuracy (that's what
evaluate_pipeline.py is for).

There is no ground truth for the fused risk level (no real paired
camera+CSI dataset exists), so this does NOT report accuracy. It runs
the real pipeline across a sample of CSI-file x image combinations and
reports a behavioral distribution: how often each risk tier comes out,
and which specific hardcoded rule fires most often. This tells you
whether the classifier's behavior looks reasonable/balanced, or whether
it's e.g. always saying DANGER, never saying CAUTION, etc.

Place this file in: src/agentic_layer/evaluate_risk_classifier.py

Usage (run from ANY directory):

    python evaluate_risk_classifier.py --max_csi_files 10 --max_images 10 --n_samples 30
"""

import argparse
import random
import sys
from pathlib import Path

# ---------------------------------------------------------------------
# Path setup -- resolved relative to THIS file.
# ---------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent.parent
CSI_PILLAR_DIR = PROJECT_ROOT / "src" / "csi_pillar"
VISION_PILLAR_DIR = PROJECT_ROOT / "src" / "vision_pillar"

MC3_DIR = CSI_PILLAR_DIR / "data" / "mc3"
TEST_IMAGES_DIR = PROJECT_ROOT / "src" / "dataset" / "test" / "images"

sys.path.insert(0, str(CSI_PILLAR_DIR))
sys.path.insert(0, str(VISION_PILLAR_DIR))

from predict_csi_unified import CSISensor, MODEL_PATHS as CSI_MODEL_FILENAMES  # noqa: E402
from risk_classifier import classify_risk  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_csi_files", type=int, default=10,
                         help="How many raw CSI .mat files to run through the sensor")
    parser.add_argument("--max_images", type=int, default=10,
                         help="How many test images to run through the vision pillar")
    parser.add_argument("--n_samples", type=int, default=30,
                         help="How many random CSI x image combinations to classify")
    args = parser.parse_args()

    random.seed(42)

    # --- Load CSI pillar once, run it on a sample of raw files ---
    print("Loading CSI pillar and running on sample files ...")
    absolute_model_paths = {
        task: str(CSI_PILLAR_DIR / filename) for task, filename in CSI_MODEL_FILENAMES.items()
    }
    sensor = CSISensor(model_paths=absolute_model_paths)

    csi_files = sorted(MC3_DIR.glob("*.mat"))[:args.max_csi_files]
    csi_results = []
    for f in csi_files:
        try:
            csi_results.append(sensor.predict_from_file(str(f)))
        except Exception as e:
            print(f"  skipped {f.name}: {e}")

    print(f"Got {len(csi_results)} CSI results.\n")

    # --- Load vision pillar once, run it on a sample of images ---
    print("Loading vision pillar and running on sample images ...")
    from ultralytics import YOLO
    import predict as vision_module

    model = YOLO(vision_module.MODEL_PATH)

    image_files = sorted(
        p for p in TEST_IMAGES_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )[:args.max_images]

    vision_results = []
    for img in image_files:
        results = model.predict(source=str(img), device="cpu", conf=0.25, verbose=False)
        result = results[0]
        confidence = {"smoke": 0.0, "fire": 0.0}
        for cls, conf in zip(result.boxes.cls, result.boxes.conf):
            class_id = int(cls)
            score = float(conf)
            if class_id == 0:
                confidence["smoke"] = max(confidence["smoke"], score)
            elif class_id == 1:
                confidence["fire"] = max(confidence["fire"], score)
        vision_results.append({
            "image": img.name,
            "smoke_confidence": confidence["smoke"],
            "fire_confidence": confidence["fire"],
        })

    print(f"Got {len(vision_results)} vision results.\n")

    if not csi_results or not vision_results:
        print("Not enough data to run the fusion classifier. Exiting.")
        return

    # --- Run the real fusion classifier across random combinations ---
    print("=" * 70)
    print(f"RISK CLASSIFIER OUTPUT -- {args.n_samples} sampled CSI x image combinations")
    print("=" * 70)
    print("NOTE: there is no ground truth for SAFE/CAUTION/DANGER, so this is")
    print("a behavioral distribution, not an accuracy score.\n")

    tier_counts = {"SAFE": 0, "CAUTION": 0, "DANGER": 0}
    reason_counts = {}
    sample_log = []

    for _ in range(args.n_samples):
        csi_result = random.choice(csi_results)
        vision_result = random.choice(vision_results)
        vision_dict = {
            "smoke_confidence": vision_result["smoke_confidence"],
            "fire_confidence": vision_result["fire_confidence"],
        }
        tier, reasons = classify_risk(csi_result, vision_dict)
        tier_counts[tier] += 1
        for r in reasons:
            key = r.split("(")[0].strip()
            reason_counts[key] = reason_counts.get(key, 0) + 1
        sample_log.append((tier, reasons))

    print("Risk level distribution:")
    for tier, count in tier_counts.items():
        pct = 100 * count / args.n_samples
        print(f"  {tier:10s}: {count:3d} / {args.n_samples} ({pct:.1f}%)")

    print("\nReason frequency (how often each rule fired):")
    if reason_counts:
        for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
            print(f"  {count:3d}x  {reason}")
    else:
        print("  (no rules fired -- every combination was SAFE)")

    print("\nFirst 10 individual verdicts (for a sanity spot-check):")
    for i, (tier, reasons) in enumerate(sample_log[:10], start=1):
        print(f"  {i}. {tier} -- {reasons[0] if reasons else ''}")


if __name__ == "__main__":
    main()