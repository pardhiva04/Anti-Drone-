"""
Stage 1 — Environment verification script.

Run this after activating your venv and installing requirements.txt:

    python verify_env.py

It checks, in order:
  1. Each core library imports without error (flask, opencv, numpy, ultralytics, torch)
  2. Reports versions so you can sanity-check compatibility
  3. Attempts to download + load the YOLOv8n weights (first real network + model test)
  4. Attempts to open your webcam (device index 0) — this step only works on a
     machine that actually has a webcam attached, so it's expected to fail/skip
     inside servers, CI runners, or remote containers without a camera.

Each check is independent and reports PASS/FAIL clearly instead of crashing on
the first failure, so you can see exactly which piece needs attention.
"""

import sys

def section(title):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def check_imports():
    section("1. Library imports + versions")
    results = {}
    try:
        import flask
        from importlib.metadata import version
        print(f"  [PASS] flask        {version('flask')}")
        results["flask"] = True
    except Exception as e:
        print(f"  [FAIL] flask        {e}")
        results["flask"] = False

    try:
        import cv2
        print(f"  [PASS] opencv-python {cv2.__version__}")
        results["cv2"] = True
    except Exception as e:
        print(f"  [FAIL] opencv-python {e}")
        results["cv2"] = False

    try:
        import numpy
        print(f"  [PASS] numpy        {numpy.__version__}")
        results["numpy"] = True
    except Exception as e:
        print(f"  [FAIL] numpy        {e}")
        results["numpy"] = False

    try:
        import torch
        print(f"  [PASS] torch        {torch.__version__}  (cuda available: {torch.cuda.is_available()})")
        results["torch"] = True
    except Exception as e:
        print(f"  [FAIL] torch        {e}")
        results["torch"] = False

    try:
        import ultralytics
        print(f"  [PASS] ultralytics  {ultralytics.__version__}")
        results["ultralytics"] = True
    except Exception as e:
        print(f"  [FAIL] ultralytics  {e}")
        results["ultralytics"] = False

    return results


def check_yolo_model():
    section("2. YOLOv8n model download + load")
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")  # auto-downloads on first run, then caches locally
        print(f"  [PASS] Model loaded. {len(model.names)} classes available.")
        print(f"         Sample classes: {list(model.names.values())[:8]}")
        return True
    except Exception as e:
        print(f"  [FAIL] Could not load YOLOv8n: {e}")
        print("         Common causes: no internet access, a firewall blocking")
        print("         github.com/githubusercontent.com, or low disk space.")
        return False


def check_webcam():
    section("3. Webcam access (device index 0)")
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("  [SKIP] No webcam detected at index 0.")
            print("         This is expected on servers/containers without a camera.")
            print("         Run this script on your own laptop/desktop to confirm webcam access.")
            return None
        ret, frame = cap.read()
        cap.release()
        if ret:
            print(f"  [PASS] Webcam opened and read a frame of shape {frame.shape}.")
            return True
        else:
            print("  [FAIL] Webcam opened but could not read a frame.")
            return False
    except Exception as e:
        print(f"  [FAIL] Webcam check raised an error: {e}")
        return False


if __name__ == "__main__":
    import_results = check_imports()
    if not all(import_results.values()):
        print("\nFix the failed imports above before continuing (re-run pip install -r requirements.txt).")
        sys.exit(1)

    yolo_ok = check_yolo_model()
    webcam_result = check_webcam()

    section("Summary")
    print(f"  Imports:    {'OK' if all(import_results.values()) else 'FAILED'}")
    print(f"  YOLO model: {'OK' if yolo_ok else 'FAILED'}")
    print(f"  Webcam:     {'OK' if webcam_result else ('SKIPPED (no camera here)' if webcam_result is None else 'FAILED')}")

    if all(import_results.values()) and yolo_ok:
        print("\nStage 1 environment is ready. Webcam check should be re-run on your own machine if skipped/failed here.")
    else:
        print("\nSome checks failed — see details above before moving to Stage 2.")
