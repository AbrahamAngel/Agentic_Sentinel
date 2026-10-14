"""
evaluate_pipeline.py

Honest evaluation of the three pieces of Agentic Sentinel's sensing
pipeline, using data that's actually sitting in the project already:

  PART A -- CSI pillar (presence, movement, machine on/off)
      Runs CSISensor.predict_from_file() on every raw .mat recording
      in src/csi_pillar/data/mc3/, compares each prediction against
      ground truth pulled from the matching *_processed.npz file in
      src/csi_pillar/data/mc3_processed/, and reports real accuracy /
      precision / recall / confusion matrices for all three tasks.

      IMPORTANT HONESTY NOTE ON MOVEMENT: movement's "ground truth"
      (from train_movement_kfold.py's compute_movement_labels) labels
      each BLOCK as moving/stationary relative to that file's OWN
      median variance -- by construction, every file ends up close to
      a 50/50 split of blocks regardless of how much real motion
      happened. There is no independent, absolute "this file shows
      a moving person" fact anywhere in this dataset. So this script
      aggregates the ground-truth block labels with the exact same
      majority-vote rule CSISensor itself uses for its predictions,
      and reports whether the deployed model agrees with that same
      proxy definition -- not a clean, independent accuracy figure
      the way presence and machine_onoff are.

  PART B -- Vision pillar (smoke, fire)
      Runs YOLO inference on every image in src/dataset/test/images/,
      compares against the YOLO-format ground-truth labels in
      src/dataset/test/labels/ (class 0 = smoke, class 1 = fire,
      matching vision_pillar/predict.py's mapping), and reports real
      precision / recall / F1 / confusion matrices for both classes.

  PART C -- Fused risk classifier (SAFE / CAUTION / DANGER)
      There is NO ground truth for this -- no real paired camera+CSI
      dataset exists (that's the whole reason the risk classifier is
      hardcoded instead of learned). So this part does NOT claim an
      accuracy score. Instead it pairs up a sample of the CSI results
      from Part A with a sample of the vision results from Part B,
      runs them through classify_risk(), and reports a behavioral
      distribution: how often each risk tier fires and which specific
      rules trigger most often. This is a coverage/sanity check, not
      a correctness metric -- the script says so again in its output.

Place this file in: src/agentic_layer/evaluate_pipeline.py

Usage (run from ANY directory -- all paths are resolved relative to
this script's own location):

    python evaluate_pipeline.py --max_csi_files 30 --max_images 100 --fusion_samples 15
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.io
from sklearn.metrics import confusion_matrix, classification_report

# ---------------------------------------------------------------------
# Path setup -- resolved relative to THIS file, same pattern as
# risk_classifier.py, so this works no matter which directory you
# launch it from.
# ---------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent            # .../src/agentic_layer
PROJECT_ROOT = THIS_DIR.parent.parent                   # project root
CSI_PILLAR_DIR = PROJECT_ROOT / "src" / "csi_pillar"
VISION_PILLAR_DIR = PROJECT_ROOT / "src" / "vision_pillar"

MC3_DIR = CSI_PILLAR_DIR / "data" / "mc3"
MC3_PROCESSED_DIR = CSI_PILLAR_DIR / "data" / "mc3_processed"
TEST_IMAGES_DIR = PROJECT_ROOT / "src" / "dataset" / "test" / "images"
TEST_LABELS_DIR = PROJECT_ROOT / "src" / "dataset" / "test" / "labels"

sys.path.insert(0, str(CSI_PILLAR_DIR))
sys.path.insert(0, str(VISION_PILLAR_DIR))

from predict_csi_unified import CSISensor, MODEL_PATHS as CSI_MODEL_FILENAMES  # noqa: E402
from risk_classifier import classify_risk  # noqa: E402

BLOCK_SIZE = 25


# ---------------------------------------------------------------------
# PART A -- CSI pillar evaluation
# ---------------------------------------------------------------------

def compute_movement_labels(amplitude, block_size=BLOCK_SIZE):
    """Identical to train_movement_kfold.py's heuristic -- reused
    verbatim so the ground truth is defined exactly the same way the
    model was trained against."""
    num_readings, num_subcarriers = amplitude.shape
    num_blocks = num_readings // block_size

    variances = np.zeros(num_blocks, dtype=np.float32)
    for b in range(num_blocks):
        start = b * block_size
        end = start + block_size
        variances[b] = np.var(amplitude[start:end, :], axis=0).mean()

    threshold = np.median(variances)
    return (variances > threshold).astype(np.float32)


def get_presence_ground_truth(npz_data):
    n_people = int(npz_data["n_people"]) if npz_data["n_people"].size > 0 else 0
    return 1 if n_people > 0 else 0  # 1 = present, 0 = no_person


def get_machine_ground_truth(npz_data):
    n_machine = int(npz_data["n_machine"]) if npz_data["n_machine"].size > 0 else 0
    status = str(npz_data["status"])
    if n_machine == 0 or status == "":
        return 0  # off
    return 1  # on


def get_movement_ground_truth(npz_data):
    amplitude = npz_data["amplitude"]
    block_labels = compute_movement_labels(amplitude)
    # Same majority-vote aggregation CSISensor uses for its own predictions
    return int(np.round(block_labels.mean()))  # 1 = moving, 0 = stationary


def find_matching_processed_file(raw_mat_path):
    processed_name = raw_mat_path.stem + "_processed.npz"
    candidate = MC3_PROCESSED_DIR / processed_name
    return candidate if candidate.exists() else None


def evaluate_csi_pillar(max_files=None):
    print("=" * 70)
    print("PART A -- CSI PILLAR EVALUATION")
    print("=" * 70)

    if not MC3_DIR.exists():
        print(f"SKIPPED: {MC3_DIR} not found.")
        return

    raw_files = sorted(MC3_DIR.glob("*.mat"))
    if max_files:
        raw_files = raw_files[:max_files]
    print(f"Found {len(raw_files)} raw .mat files to evaluate (capped by --max_csi_files if set).\n")

    absolute_model_paths = {
        task: str(CSI_PILLAR_DIR / filename) for task, filename in CSI_MODEL_FILENAMES.items()
    }
    sensor = CSISensor(model_paths=absolute_model_paths)

    y_true = {"presence": [], "movement": [], "machine_onoff": []}
    y_pred = {"presence": [], "movement": [], "machine_onoff": []}

    skipped = 0
    for i, raw_path in enumerate(raw_files, start=1):
        processed_path = find_matching_processed_file(raw_path)
        if processed_path is None:
            print(f"  [{i}/{len(raw_files)}] {raw_path.name}: SKIPPED (no matching processed .npz found)")
            skipped += 1
            continue

        try:
            npz_data = np.load(processed_path, allow_pickle=True)
            if npz_data["amplitude"].shape[1] != 64:
                print(f"  [{i}/{len(raw_files)}] {raw_path.name}: SKIPPED (not 64-subcarrier)")
                skipped += 1
                continue

            prediction = sensor.predict_from_file(str(raw_path))

            true_presence = get_presence_ground_truth(npz_data)
            true_machine = get_machine_ground_truth(npz_data)
            true_movement = get_movement_ground_truth(npz_data)

            pred_presence = 1 if prediction["presence"]["label"] == "present" else 0
            pred_machine = 1 if prediction["machine_onoff"]["label"] == "on" else 0
            pred_movement = 1 if prediction["movement"]["label"] == "moving" else 0

            y_true["presence"].append(true_presence)
            y_pred["presence"].append(pred_presence)
            y_true["machine_onoff"].append(true_machine)
            y_pred["machine_onoff"].append(pred_machine)
            y_true["movement"].append(true_movement)
            y_pred["movement"].append(pred_movement)

            print(f"  [{i}/{len(raw_files)}] {raw_path.name}: OK")

        except Exception as e:
            print(f"  [{i}/{len(raw_files)}] {raw_path.name}: SKIPPED (error: {e})")
            skipped += 1
            continue

    print(f"\nEvaluated {len(y_true['presence'])} files, skipped {skipped}.\n")

    task_label_names = {
        "presence": ["no_person", "present"],
        "movement": ["stationary", "moving"],
        "machine_onoff": ["off", "on"],
    }

    for task in ["presence", "movement", "machine_onoff"]:
        if len(y_true[task]) == 0:
            continue
        print("-" * 70)
        print(f"TASK: {task}")
        if task == "movement":
            print("(Reminder: ground truth here is the model's own training-time proxy")
            print(" label, aggregated the same way predictions are -- see docstring.)")
        print("-" * 70)
        acc = np.mean(np.array(y_true[task]) == np.array(y_pred[task]))
        print(f"Accuracy: {acc:.4f}")
        print("Confusion matrix:")
        print(confusion_matrix(y_true[task], y_pred[task]))
        print(classification_report(
            y_true[task], y_pred[task],
            target_names=task_label_names[task], zero_division=0,
        ))


# ---------------------------------------------------------------------
# PART B -- Vision pillar evaluation
# ---------------------------------------------------------------------

def get_vision_ground_truth(label_path):
    """Returns (smoke_present, fire_present) as 0/1 from a YOLO-format
    label file. A missing or empty file means no smoke/fire (background
    image) -- class 0 = smoke, class 1 = fire, per predict.py's mapping."""
    if not label_path.exists():
        return 0, 0
    smoke_present = 0
    fire_present = 0
    with open(label_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            class_id = int(line.split()[0])
            if class_id == 0:
                smoke_present = 1
            elif class_id == 1:
                fire_present = 1
    return smoke_present, fire_present


def evaluate_vision_pillar(max_images=None):
    print("\n" + "=" * 70)
    print("PART B -- VISION PILLAR EVALUATION")
    print("=" * 70)

    if not TEST_IMAGES_DIR.exists():
        print(f"SKIPPED: {TEST_IMAGES_DIR} not found.")
        return []

    from ultralytics import YOLO
    import predict as vision_module  # the teammate's predict.py, as a module

    model = YOLO(vision_module.MODEL_PATH)

    image_files = sorted(
        p for p in TEST_IMAGES_DIR.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if max_images:
        image_files = image_files[:max_images]
    print(f"Found {len(image_files)} test images to evaluate (capped by --max_images if set).\n")

    smoke_true, smoke_pred = [], []
    fire_true, fire_pred = [], []
    vision_results_for_fusion = []  # kept for Part C

    for i, image_path in enumerate(image_files, start=1):
        label_path = TEST_LABELS_DIR / (image_path.stem + ".txt")
        true_smoke, true_fire = get_vision_ground_truth(label_path)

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

        pred_smoke = 1 if confidence["smoke"] > 0 else 0
        pred_fire = 1 if confidence["fire"] > 0 else 0

        smoke_true.append(true_smoke)
        smoke_pred.append(pred_smoke)
        fire_true.append(true_fire)
        fire_pred.append(pred_fire)

        vision_results_for_fusion.append({
            "image": image_path.name,
            "smoke_confidence": confidence["smoke"],
            "fire_confidence": confidence["fire"],
        })

        if i % 20 == 0 or i == len(image_files):
            print(f"  [{i}/{len(image_files)}] processed ...")

    for name, y_true, y_pred in [("SMOKE", smoke_true, smoke_pred), ("FIRE", fire_true, fire_pred)]:
        print("-" * 70)
        print(f"CLASS: {name}")
        print("-" * 70)
        acc = np.mean(np.array(y_true) == np.array(y_pred))
        print(f"Accuracy: {acc:.4f}")
        print("Confusion matrix:")
        print(confusion_matrix(y_true, y_pred))
        print(classification_report(y_true, y_pred, target_names=["absent", "present"], zero_division=0))

    return vision_results_for_fusion


# ---------------------------------------------------------------------
# PART C -- Fused risk classifier behavioral distribution
# ---------------------------------------------------------------------

def evaluate_fusion_behavior(csi_sample_results, vision_sample_results, n_samples=15):
    print("\n" + "=" * 70)
    print("PART C -- FUSED RISK CLASSIFIER: BEHAVIORAL DISTRIBUTION")
    print("=" * 70)
    print("NOTE: there is no ground truth for SAFE/CAUTION/DANGER -- no real")
    print("paired camera+CSI dataset exists. This is NOT an accuracy score.")
    print("It just samples CSI x vision combinations and reports how the")
    print("hardcoded rules actually behave, as a coverage/sanity check.\n")

    if not csi_sample_results or not vision_sample_results:
        print("SKIPPED: need at least one CSI result and one vision result.")
        return

    import random
    random.seed(42)

    pairs = []
    for _ in range(n_samples):
        csi_result = random.choice(csi_sample_results)
        vision_result = random.choice(vision_sample_results)
        pairs.append((csi_result, vision_result))

    tier_counts = {"SAFE": 0, "CAUTION": 0, "DANGER": 0}
    reason_counts = {}

    for csi_result, vision_result in pairs:
        vision_dict = {
            "smoke_confidence": vision_result["smoke_confidence"],
            "fire_confidence": vision_result["fire_confidence"],
        }
        tier, reasons = classify_risk(csi_result, vision_dict)
        tier_counts[tier] += 1
        for r in reasons:
            # bucket by the leading phrase so similar reasons group together
            key = r.split("(")[0].strip()
            reason_counts[key] = reason_counts.get(key, 0) + 1

    print(f"Sampled {len(pairs)} CSI x vision combinations:\n")
    for tier, count in tier_counts.items():
        pct = 100 * count / len(pairs)
        print(f"  {tier:10s}: {count:3d} ({pct:.1f}%)")

    print("\nReason frequency (how often each rule fired):")
    for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
        print(f"  {count:3d}x  {reason}")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_csi_files", type=int, default=None,
                         help="Cap how many raw CSI files to evaluate (default: all)")
    parser.add_argument("--max_images", type=int, default=None,
                         help="Cap how many test images to evaluate (default: all)")
    parser.add_argument("--fusion_samples", type=int, default=15,
                         help="How many random CSI x image combinations to sample for Part C")
    args = parser.parse_args()

    evaluate_csi_pillar(max_files=args.max_csi_files)
    vision_results = evaluate_vision_pillar(max_images=args.max_images)

    # Part C needs CSI-task-shaped dicts (same shape as CSISensor's
    # output), so re-run a small CSI sample here purely for sampling
    # convenience in the fusion step.
    print("\nRe-gathering a small CSI sample for the fusion behavior check ...")
    absolute_model_paths = {
        task: str(CSI_PILLAR_DIR / filename) for task, filename in CSI_MODEL_FILENAMES.items()
    }
    sensor = CSISensor(model_paths=absolute_model_paths)
    csi_sample_results = []
    sample_files = sorted(MC3_DIR.glob("*.mat"))[:max(args.fusion_samples, 5)]
    for raw_path in sample_files:
        try:
            csi_sample_results.append(sensor.predict_from_file(str(raw_path)))
        except Exception:
            continue

    evaluate_fusion_behavior(csi_sample_results, vision_results, n_samples=args.fusion_samples)


if __name__ == "__main__":
    main()