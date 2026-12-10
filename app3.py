"""
Anti-Drone System — Stage 9.

Stage 7 (dual YOLO, auto-zoom verify, DINOv2 friend/foe, camera scan, Gemini identify) plus:
  - Friend / Foe only. Anything not matched to a registered friend is a FOE.
  - Tabbed dashboard: Live | Registry | Event Log | Objects.
  - Every FOE detection saves a snapshot (zoomed crop + annotated full frame) to ./foe_snapshots
  - Structured event log (time, class, drone id, identity, match %, confidence, size,
    range, position, snapshot). Click a row to open the snapshot. Log persists in events.jsonl
  - Short alert beep in the browser on every new FOE (toggle in the top bar).
  - Far / small targets: tile scan finds them, zoom-verify confirms them, the view auto-zooms,
    and the drone shows ANALYZING until enough votes agree, then FRIEND / FOE.
  - Stage 9: Telegram alerts. When a FOE is confirmed, everyone on the "Notify" tab gets a
    Telegram message with the zoomed snapshot. People are managed in the dashboard and saved
    in notify.json.

Install (once):
    pip install torch transformers flask opencv-python ultralytics numpy google-genai requests

Telegram setup (once):
    1. In Telegram, talk to @BotFather, send /newbot, copy the token it gives you.
    2. Set the token, then reopen the terminal:
         Windows PowerShell:  setx TELEGRAM_BOT_TOKEN "your_token"
    3. Each person to notify opens your bot in Telegram and presses Start.
    4. In the dashboard: Notify tab -> Find people -> pick them -> Add person -> Send test.

Run:
    python app_stage9.py
Open http://localhost:5000
"""

import json
import os
import time
import queue
import re
import threading
from collections import Counter, deque

import cv2
import numpy as np
import requests
import torch
from flask import Flask, Response, jsonify, request, send_from_directory
from transformers import AutoModel
from ultralytics import YOLO

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

app = Flask(__name__)

# ── Config ───────────────────────────────────────────────────────────────────

DRONE_MODEL_PATH = r"C:\Users\pardh\Downloads\MP\files\drone_dataset\runs\detect\train-8\weights\best.pt"
COCO_MODEL_PATH = "yolov8n.pt"
REGISTRY_FILE = "registry.json"
EVENTS_FILE = "events.jsonl"
SNAP_DIR = os.path.abspath("foe_snapshots")
EVENTS_MAX = 500

DEFAULT_CAMERA = 0
CAP_WIDTH, CAP_HEIGHT = 1280, 720      # applies to device indexes only; IP streams: set in the phone app
SCAN_MAX_INDEX = 6

DRONE_CONF = 0.60
DRONE_CANDIDATE_CONF = 0.25
COCO_CONF = 0.40
IMGSZ = 960                            # 640 = fastest, 1280 = best for far targets (needs a GPU)
COCO_EVERY = 1
IOU_SUPPRESS = 0.50
AERIAL_CLASSES = {"bird", "airplane", "kite", "helicopter"}

ZOOM_MIN_BOX = 40
ZOOM_PAD = 1.0
ZOOM_MIN_WINDOW = 96
ZOOM_SIZE = 480
ZOOM_MAX_PER_FRAME = 2

TILE_SCAN_EVERY = 3                    # far-target tile scan runs on every Nth frame when nothing is found
TILE_FRAC = 0.6                        # each tile covers this fraction of the frame (2x2 overlapping tiles)

TARGET_VIEW_SIZE = 320
TARGET_VIEW_PAD = 0.6
ZOOM_VIEW_FACTOR = 4.0

MATCH_THRESHOLD = 0.70
TOP_K = 3
CLASSIFY_EVERY = 2
VOTE_WINDOW = 8
CONFIRM_VOTES = 3                      # votes needed before a drone is called FRIEND / FOE (and alerts fire)
TRACK_IOU = 0.30
TRACK_MAX_MISSED = 15
ENROLL_SAMPLES = 100
ENROLL_EVERY = 1
MIN_CROP = 12

SNAP_CROP_SIZE = 640
SNAP_FRIENDS = False                   # also save snapshots for friends

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")

NOTIFY_FILE = "notify.json"
NOTIFY_COOLDOWN = 20                   # seconds: minimum gap between Telegram alerts to the same person

# ── Gemini (drone identification) ────────────────────────────────────────────

gemini = None
if genai is not None and os.environ.get("GEMINI_API_KEY"):
    try:
        gemini = genai.Client()
        print("Gemini ready.")
    except Exception as e:
        print(f"Gemini init failed: {e}")
else:
    print("Gemini disabled (install google-genai and set GEMINI_API_KEY to enable).")

identify_cache = {}
clean_jpeg = None

IDENTIFY_PROMPT = """This is a camera crop of a small unmanned aerial vehicle (drone or toy drone).
Reply in plain text, short lines, no markdown:
Type: (quadcopter / toy drone / fixed-wing / other)
Likely make and model: (best guess, or unknown)
Confidence: low / medium / high
Visible features: (rotors, camera, size class, colors)
Known specs: (weight, flight time, range, camera, price; only if the model is identified)
If you cannot identify it, say so. Do not invent specs."""


def identify_drone(jpeg_bytes):
    parts = [types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"), IDENTIFY_PROMPT]
    try:
        cfg = types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())])
        return gemini.models.generate_content(model=GEMINI_MODEL, contents=parts, config=cfg).text
    except Exception:
        return gemini.models.generate_content(model=GEMINI_MODEL, contents=parts).text


# ── Models ───────────────────────────────────────────────────────────────────

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

print("Loading YOLO models …")
drone_model = YOLO(DRONE_MODEL_PATH)
coco_model = YOLO(COCO_MODEL_PATH)

print("Loading DINOv2-small embedder …")
embedder = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@torch.no_grad()
def embed(crops):
    """List of BGR crops -> (N, D) L2-normalised embeddings."""
    batch = []
    for c in crops:
        rgb = cv2.cvtColor(cv2.resize(c, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        batch.append(((rgb - MEAN) / STD).transpose(2, 0, 1))
    x = torch.from_numpy(np.stack(batch)).to(device)
    h = embedder(pixel_values=x).last_hidden_state
    feat = torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1)
    feat = torch.nn.functional.normalize(feat, dim=1)
    return feat.cpu().numpy()


# ── Registry ─────────────────────────────────────────────────────────────────

registry = {}
state_lock = threading.Lock()
threshold = MATCH_THRESHOLD


def save_registry():
    data = {n: {"label": v["label"], "emb": v["emb"].tolist()} for n, v in registry.items()}
    with open(REGISTRY_FILE, "w") as f:
        json.dump(data, f)


def load_registry():
    if os.path.exists(REGISTRY_FILE):
        with open(REGISTRY_FILE) as f:
            data = json.load(f)
        for n, v in data.items():
            registry[n] = {"label": v["label"], "emb": np.array(v["emb"], dtype=np.float32)}
        print(f"Loaded {len(registry)} drone(s) from {REGISTRY_FILE}")


load_registry()


def classify(vec):
    """Always returns friend or foe. Only a confident match to a registered FRIEND is friend;
    a match to a registered foe, or no confident match at all, is foe."""
    with state_lock:
        items = [(n, v["label"], v["emb"]) for n, v in registry.items()]
        thr = threshold
    best_name, best_label, best_score = None, "foe", 0.0
    for name, label, e in items:
        sims = np.sort(e @ vec)
        score = float(sims[-min(TOP_K, len(sims)):].mean())
        if best_name is None or score > best_score:
            best_name, best_label, best_score = name, label, score
    if best_name is None or best_score < thr:
        return "foe", None, max(best_score, 0.0)
    return best_label, best_name, best_score


# ── Camera manager ───────────────────────────────────────────────────────────

def backend_for(source):
    return cv2.CAP_DSHOW if (os.name == "nt" and isinstance(source, int)) else cv2.CAP_ANY


class CameraManager:
    def __init__(self, source):
        self.lock = threading.Lock()
        self.cap = None
        self.requested = source
        self.active = None
        self.error = ""
        self.generation = 0
        self.last_try = 0.0

    def request(self, source):
        self.requested = source

    def _release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    @staticmethod
    def _try_open(source):
        """Open a source. Virtual cams (DroidCam) can need warm-up, so retry reads."""
        attempts = (True, False) if isinstance(source, int) else (False,)
        for set_res in attempts:
            cap = cv2.VideoCapture(source, backend_for(source))
            if not cap.isOpened():
                cap.release()
                continue
            if set_res:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
            for _ in range(8):
                ok, _frame = cap.read()
                if ok:
                    return cap
                time.sleep(0.1)
            cap.release()
        return None

    def _connect(self):
        now = time.time()
        switching = self.active is not None and self.requested != self.active
        if not switching and now - self.last_try < 2.0:
            return
        self.last_try = now
        previous = self.active
        self._release()

        cap = self._try_open(self.requested)
        if cap is not None:
            self.cap, self.active, self.error = cap, self.requested, ""
            self.generation += 1
            return

        failed = self.requested
        self.active = None
        self.error = (f"Could not open camera source {failed!r}. "
                      f"Use 'Scan devices' to find the right index.")
        if previous is not None:
            cap = self._try_open(previous)
            if cap is not None:
                self.cap, self.active, self.requested = cap, previous, previous
                self.error = f"Source {failed!r} not available. Staying on {previous!r}."
                self.generation += 1

    def read(self):
        with self.lock:
            if self.cap is None or self.requested != self.active:
                self._connect()
            if self.cap is None:
                return False, None
            ok, frame = self.cap.read()
            if not ok:
                self.error = "Camera stopped sending frames"
                self._release()
                self.active = None
                return False, None
            return True, frame


cam = CameraManager(DEFAULT_CAMERA)

# ── Shared state / event log ─────────────────────────────────────────────────

stats = {"fps": 0.0, "objects": [], "drones": [], "target": None}
enroll = {"active": False, "name": "", "label": "", "count": 0, "buffer": []}
events = deque(maxlen=EVENTS_MAX)
event_lock = threading.Lock()
event_seq = 0
latest_jpeg = None
zoom_jpeg = None
view = {"enabled": True, "cx": None, "cy": None, "size": None}   # auto-zoom on by default

os.makedirs(SNAP_DIR, exist_ok=True)


def new_event_id():
    global event_seq
    with event_lock:
        event_seq += 1
        return event_seq


def log_event(kind, text, eid=None, **extra):
    """kind: foe | friend | system. Extra fields carry the drone details."""
    if eid is None:
        eid = new_event_id()
    ev = {"id": eid, "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "t": time.strftime("%H:%M:%S"),
          "kind": kind, "text": text, **extra}
    with event_lock:
        events.append(ev)
        try:
            with open(EVENTS_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev) + "\n")
        except OSError:
            pass


def load_events():
    global event_seq
    if not os.path.exists(EVENTS_FILE):
        return
    try:
        with open(EVENTS_FILE, encoding="utf-8") as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                events.append(ev)
                event_seq = max(event_seq, int(ev.get("id", 0)))
    except OSError:
        pass


load_events()

# ── Telegram alerts ──────────────────────────────────────────────────────────

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
notify_lock = threading.Lock()
notify_cfg = {"enabled": True, "contacts": {}}      # contacts: chat_id -> {"name", "enabled"}
notify_last = {}                                    # chat_id -> time of the last alert sent
notify_queue = queue.Queue()


def save_notify():
    """Write notify.json. Call with notify_lock held."""
    try:
        with open(NOTIFY_FILE, "w", encoding="utf-8") as f:
            json.dump(notify_cfg, f, indent=2)
    except OSError:
        pass


def load_notify():
    if not os.path.exists(NOTIFY_FILE):
        return
    try:
        with open(NOTIFY_FILE, encoding="utf-8") as f:
            data = json.load(f)
        notify_cfg["enabled"] = bool(data.get("enabled", True))
        notify_cfg["contacts"] = {
            str(k): {"name": str(v.get("name", k)), "enabled": bool(v.get("enabled", True))}
            for k, v in data.get("contacts", {}).items()}
    except (OSError, ValueError, AttributeError):
        pass


def scrub(msg):
    """Never let the bot token leak into the log or the UI (request errors contain the URL)."""
    msg = str(msg)
    return msg.replace(TELEGRAM_TOKEN, "***") if TELEGRAM_TOKEN else msg


def tg_call(method, data=None, files=None, timeout=15):
    """Returns (ok, error_text, result)."""
    if not TELEGRAM_TOKEN:
        return False, "TELEGRAM_BOT_TOKEN is not set", None
    try:
        r = requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/{method}",
                          data=data, files=files, timeout=timeout)
        j = r.json()
    except Exception as e:
        return False, scrub(e), None
    if not j.get("ok"):
        return False, scrub(j.get("description", f"HTTP {r.status_code}")), None
    return True, "", j.get("result")


def tg_send(chat_id, text, photo_path=None):
    """Send a photo with caption (falls back to plain text). Returns (ok, error_text)."""
    if photo_path and os.path.exists(photo_path):
        with open(photo_path, "rb") as f:
            ok, err, _ = tg_call("sendPhoto", data={"chat_id": chat_id, "caption": text},
                                 files={"photo": f}, timeout=30)
        if ok:
            return True, ""
    ok, err, _ = tg_call("sendMessage", data={"chat_id": chat_id, "text": text})
    return ok, err


def notify_worker():
    """Background thread: sends queued alerts so a slow network never slows the video."""
    while True:
        text, photo = notify_queue.get()
        with notify_lock:
            enabled = notify_cfg["enabled"]
            targets = [(cid, c["name"]) for cid, c in notify_cfg["contacts"].items() if c.get("enabled", True)]
        if not enabled or not TELEGRAM_TOKEN:
            continue
        for cid, name in targets:
            now = time.time()
            if now - notify_last.get(cid, 0) < NOTIFY_COOLDOWN:
                continue
            notify_last[cid] = now
            ok, err = tg_send(cid, text, photo)
            log_event("system", f"Telegram alert sent to {name}" if ok
                      else f"Telegram alert to {name} FAILED: {err}")


def notify_foe(info):
    """Queue an alert for a confirmed foe. info = the event details from record_detection."""
    if not TELEGRAM_TOKEN:
        return
    who = (f"registered foe '{info['name']}'" if info.get("name")
           else "unregistered drone (not on the friend list)")
    size = info.get("size") or [0, 0]
    text = (f"FOE DETECTED\n"
            f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Drone #{info['tid']}: {who}\n"
            f"Range: {info.get('rng', '-')}   Position: {info.get('pos', '-')}\n"
            f"Size: {size[0]}x{size[1]} px   Confidence: {info.get('conf', 0):.0%}")
    photo = os.path.join(SNAP_DIR, info["image"]) if info.get("image") else None
    notify_queue.put((text, photo))


load_notify()
threading.Thread(target=notify_worker, daemon=True).start()

# ── Detection ────────────────────────────────────────────────────────────────

coco_cache = []


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def square_window(frame, box, pad):
    """Square crop window around a box. Returns (roi, rx1, ry1) or (None, 0, 0)."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    side = int(max(x2 - x1, y2 - y1) * (1 + 2 * pad))
    side = max(side, ZOOM_MIN_WINDOW)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    half = side // 2
    rx1, ry1 = max(0, cx - half), max(0, cy - half)
    rx2, ry2 = min(W, cx + half), min(H, cy + half)
    roi = frame[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return None, 0, 0
    return roi, rx1, ry1


def zoom_verify(frame, box):
    """Crop around a possible drone, upscale, re-run the drone model."""
    roi, rx1, ry1 = square_window(frame, box, ZOOM_PAD)
    if roi is None:
        return None
    scale = ZOOM_SIZE / max(roi.shape[:2])
    big = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    best = None
    for r in drone_model(big, conf=DRONE_CONF, imgsz=ZOOM_SIZE, verbose=False):
        for b in r.boxes:
            c = float(b.conf[0])
            if best is None or c > best[1]:
                best = (b.xyxy[0].tolist(), c)
    if best is None:
        return None
    bx = best[0]
    return {
        "box": [int(rx1 + bx[0] / scale), int(ry1 + bx[1] / scale),
                int(rx1 + bx[2] / scale), int(ry1 + bx[3] / scale)],
        "conf": best[1], "zoomed": True,
    }


def tile_candidates(frame, blockers):
    """Far-target scan: run the drone model on 2x2 overlapping tiles so tiny objects get more pixels."""
    H, W = frame.shape[:2]
    tw, th = int(W * TILE_FRAC), int(H * TILE_FRAC)
    found = []
    for ty in (0, H - th):
        for tx in (0, W - tw):
            tile = frame[ty:ty + th, tx:tx + tw]
            for r in drone_model(tile, conf=DRONE_CANDIDATE_CONF, imgsz=IMGSZ, verbose=False):
                for b in r.boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    box = [x1 + tx, y1 + ty, x2 + tx, y2 + ty]
                    if any(iou(box, o["box"]) > IOU_SUPPRESS for o in blockers):
                        continue
                    found.append((box, float(b.conf[0])))
    found.sort(key=lambda c: -c[1])
    kept = []
    for box, conf in found:
        if all(iou(box, k[0]) < 0.4 for k in kept):
            kept.append((box, conf))
    return kept


def detect_drones(frame, blockers, frame_idx):
    """Full-frame pass, zoom-verify uncertain / tiny candidates, tile scan for far targets."""
    cands = []
    for r in drone_model(frame, conf=DRONE_CANDIDATE_CONF, imgsz=IMGSZ, verbose=False):
        for b in r.boxes:
            box = list(map(int, b.xyxy[0]))
            if any(iou(box, o["box"]) > IOU_SUPPRESS for o in blockers):
                continue
            cands.append((box, float(b.conf[0])))
    cands.sort(key=lambda c: -c[1])

    out, budget = [], ZOOM_MAX_PER_FRAME
    for box, conf in cands:
        small = max(box[2] - box[0], box[3] - box[1]) < ZOOM_MIN_BOX
        if conf >= DRONE_CONF and not small:
            out.append({"box": box, "conf": conf, "zoomed": False})
            continue
        if budget > 0:
            budget -= 1
            refined = zoom_verify(frame, box)
            if refined is not None:
                out.append(refined)
                continue
        if conf >= DRONE_CONF:
            out.append({"box": box, "conf": conf, "zoomed": False})

    # Nothing found: look for something far away. Candidates must pass the zoom check.
    if not out and frame_idx % TILE_SCAN_EVERY == 0:
        tile_budget = ZOOM_MAX_PER_FRAME
        for box, _conf in tile_candidates(frame, blockers):
            if tile_budget <= 0:
                break
            tile_budget -= 1
            refined = zoom_verify(frame, box)
            if refined is not None:
                out.append(refined)
    return out


def detect(frame, frame_idx):
    """Returns (coco_dets, drone_dets)."""
    global coco_cache
    if frame_idx % COCO_EVERY == 0:
        dets = []
        for r in coco_model(frame, conf=COCO_CONF, imgsz=IMGSZ, verbose=False):
            for b in r.boxes:
                label = coco_model.names[int(b.cls[0])]
                dets.append({
                    "box": list(map(int, b.xyxy[0])), "label": label, "conf": float(b.conf[0]),
                    "kind": "aerial" if label in AERIAL_CLASSES else "object",
                })
        coco_cache = dets
    blockers = [d for d in coco_cache if d["kind"] == "object"]
    return coco_cache, detect_drones(frame, blockers, frame_idx)


def crop_box(frame, box, pad=0.10):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    x1, y1 = max(0, x1 - px), max(0, y1 - py)
    x2, y2 = min(w, x2 + px), min(h, y2 + py)
    if x2 - x1 < MIN_CROP or y2 - y1 < MIN_CROP:
        return None
    return frame[y1:y2, x1:x2]


# ── Drawing helpers / track presentation ─────────────────────────────────────

COLOURS = {
    "friend": (0, 220, 0), "foe": (0, 0, 255), "analyzing": (255, 200, 0),
    "aerial": (255, 160, 0), "object": (170, 170, 170),
}


def is_confirmed(t):
    return len(t["votes"]) >= CONFIRM_VOTES


def track_colour(t):
    return COLOURS[t["label"]] if is_confirmed(t) else COLOURS["analyzing"]


def track_caption(t):
    if not is_confirmed(t):
        return "ANALYZING..."
    who = f" {t['name']} {t['score']:.0%}" if t["name"] else ""
    return f"{t['label'].upper()}{who}" + (" [Z]" if t.get("zoomed") else "")


def position_name(box, W, H):
    cx, cy = (box[0] + box[2]) / 2 / W, (box[1] + box[3]) / 2 / H
    col = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "center"
    row = "top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "middle"
    return "center" if (row == "middle" and col == "center") else f"{row}-{col}"


def range_name(box, W):
    f = max(box[2] - box[0], box[3] - box[1]) / W
    return "far" if f < 0.05 else "mid" if f < 0.15 else "near"


# ── Snapshots + detection events ─────────────────────────────────────────────

def save_snapshots(raw, eid, tid, t):
    """Save a zoomed crop and an annotated full frame. Returns (crop_name, full_name)."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = f"{t['label']}_{stamp}_e{eid}_d{tid}"
    crop_name = full_name = None

    roi, _, _ = square_window(raw, t["box"], TARGET_VIEW_PAD)
    if roi is not None:
        scale = SNAP_CROP_SIZE / max(roi.shape[:2])
        roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        name = base + "_zoom.jpg"
        if cv2.imwrite(os.path.join(SNAP_DIR, name), roi, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            crop_name = name

    full = raw.copy()
    x1, y1, x2, y2 = t["box"]
    colour = COLOURS[t["label"]]
    cv2.rectangle(full, (x1, y1), (x2, y2), colour, 3)
    cv2.putText(full, f"{t['label'].upper()} #{tid}  {time.strftime('%Y-%m-%d %H:%M:%S')}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA)
    name = base + "_frame.jpg"
    if cv2.imwrite(os.path.join(SNAP_DIR, name), full, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        full_name = name
    return crop_name, full_name


def record_detection(raw, tid, t):
    H, W = raw.shape[:2]
    box = t["box"]
    eid = new_event_id()
    image = full = None
    if t["label"] == "foe" or SNAP_FRIENDS:
        image, full = save_snapshots(raw, eid, tid, t)

    if t["label"] == "foe":
        text = (f"Drone #{tid} is a registered FOE ({t['name']})" if t["name"]
                else f"Drone #{tid} is not on the friend list")
    else:
        text = f"Drone #{tid} identified as FRIEND ({t['name']})"

    info = dict(tid=tid, name=t["name"],
                score=round(float(t["score"]), 3), conf=round(float(t["conf"]), 3),
                size=[int(box[2] - box[0]), int(box[3] - box[1])],
                rng=range_name(box, W), pos=position_name(box, W, H),
                zoomed=bool(t.get("zoomed")), camera=str(cam.active),
                image=image, full=full)
    log_event(t["label"], text, eid=eid, **info)
    if t["label"] == "foe":
        notify_foe(info)


# ── Tracker ──────────────────────────────────────────────────────────────────

tracks = {}
next_track_id = 1


def update_tracks(frame, drone_dets, frame_idx):
    global next_track_id
    for t in tracks.values():
        t["matched"] = False

    for d in drone_dets:
        best_id, best_iou = None, TRACK_IOU
        for tid, t in tracks.items():
            if t["matched"]:
                continue
            v = iou(d["box"], t["box"])
            if v > best_iou:
                best_id, best_iou = tid, v
        if best_id is None:
            best_id = next_track_id
            next_track_id += 1
            tracks[best_id] = {"votes": deque(maxlen=VOTE_WINDOW), "label": "foe", "name": None,
                               "score": 0.0, "missed": 0, "born": frame_idx, "logged": None}
        tracks[best_id].update(box=d["box"], conf=d["conf"], zoomed=d.get("zoomed", False),
                               matched=True, missed=0)

    for tid in list(tracks):
        if not tracks[tid]["matched"]:
            tracks[tid]["missed"] += 1
            if tracks[tid]["missed"] > TRACK_MAX_MISSED:
                del tracks[tid]

    due = [(tid, t) for tid, t in tracks.items()
           if t["matched"] and ((frame_idx - t["born"]) % CLASSIFY_EVERY == 0)]
    crops, ids = [], []
    for tid, t in due:
        c = crop_box(frame, t["box"])
        if c is not None:
            crops.append(c)
            ids.append(tid)
    if crops:
        vecs = embed(crops)
        for tid, vec in zip(ids, vecs):
            label, name, score = classify(vec)
            t = tracks[tid]
            t["votes"].append((label, name))
            (t["label"], t["name"]), _ = Counter(t["votes"]).most_common(1)[0]
            t["score"] = score

    # Only confirmed tracks (enough agreeing votes) produce events, snapshots and sound.
    for tid, t in tracks.items():
        if t["matched"] and is_confirmed(t) and t["logged"] != t["label"]:
            t["logged"] = t["label"]
            record_detection(frame, tid, t)


# ── Enrollment ───────────────────────────────────────────────────────────────

def enrollment_step(frame, drone_dets, frame_idx):
    if not enroll["active"] or not drone_dets or frame_idx % ENROLL_EVERY != 0:
        return
    best = max(drone_dets, key=lambda d: d["conf"])
    c = crop_box(frame, best["box"])
    if c is None:
        return
    enroll["buffer"].append(embed([c])[0])
    enroll["count"] = len(enroll["buffer"])

    if enroll["count"] >= ENROLL_SAMPLES:
        new = np.stack(enroll["buffer"]).astype(np.float32)
        with state_lock:
            name, label = enroll["name"], enroll["label"]
            if name in registry and registry[name]["label"] == label:
                registry[name]["emb"] = np.concatenate([registry[name]["emb"], new])
            else:
                registry[name] = {"label": label, "emb": new}
            save_registry()
        enroll.update(active=False, buffer=[])
        log_event("system", f"Enrolled '{name}' as {label.upper()} ({len(new)} samples)")


# ── Drawing / views ──────────────────────────────────────────────────────────

def draw_label(frame, box, caption, colour, thickness):
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thickness)
    (tw, th), bl = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x1, y1 - th - bl - 4), (x1 + tw + 4, y1), colour, -1)
    cv2.putText(frame, caption, (x1 + 2, y1 - bl - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)


def overlay_text(frame, fps):
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 180), 2, cv2.LINE_AA)
    if enroll["active"]:
        msg = f"ENROLLING {enroll['name']} ({enroll['label']}): {enroll['count']}/{ENROLL_SAMPLES}"
        cv2.putText(frame, msg, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)


def placeholder(msg):
    img = np.zeros((480, 640, 3), np.uint8)
    cv2.putText(img, "NO CAMERA SIGNAL", (150, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2, cv2.LINE_AA)
    for i, line in enumerate([msg[j:j + 70] for j in range(0, min(len(msg), 140), 70)]):
        cv2.putText(img, line, (40, 260 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1, cv2.LINE_AA)
    return img


def to_jpeg(frame, quality=80):
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None


def make_target_view(raw, tid, t):
    """Zoomed crop of the target with a status banner (from the clean frame)."""
    roi, _, _ = square_window(raw, t["box"], TARGET_VIEW_PAD)
    if roi is None:
        return None, None
    scale = TARGET_VIEW_SIZE / max(roi.shape[:2])
    roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    clean = to_jpeg(roi, 92)                       # no banner, used for Gemini
    roi = cv2.copyMakeBorder(roi, 30, 4, 4, 4, cv2.BORDER_CONSTANT, value=track_colour(t))
    cv2.putText(roi, f"#{tid} {track_caption(t)}", (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return to_jpeg(roi, 88), clean


def apply_view_zoom(frame, target):
    """Smoothly zoom the displayed feed onto the target (display only)."""
    H, W = frame.shape[:2]
    if not view["enabled"] or target is None:
        view["cx"] = None
        return frame
    x1, y1, x2, y2 = target["box"]
    tcx, tcy = (x1 + x2) / 2, (y1 + y2) / 2
    tsize = min(max(max(x2 - x1, y2 - y1) * ZOOM_VIEW_FACTOR, 0.25 * W), W)
    if view["cx"] is None:
        view.update(cx=tcx, cy=tcy, size=tsize)
    else:
        a = 0.25
        view["cx"] += a * (tcx - view["cx"])
        view["cy"] += a * (tcy - view["cy"])
        view["size"] += a * (tsize - view["size"])
    cw = view["size"]
    ch = cw * H / W
    x0 = min(max(view["cx"] - cw / 2, 0), W - cw)
    y0 = min(max(view["cy"] - ch / 2, 0), H - ch)
    crop = frame[int(y0):int(y0 + ch), int(x0):int(x0 + cw)]
    if crop.size == 0:
        return frame
    out = cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)
    cv2.putText(out, "AUTO-ZOOM", (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2, cv2.LINE_AA)
    return out


# ── Frame generator ──────────────────────────────────────────────────────────

def generate_frames():
    global latest_jpeg, zoom_jpeg, coco_cache, clean_jpeg
    frame_idx, fps_counter, t_fps = 0, 0, time.time()
    last_gen = -1

    while True:
        ok, frame = cam.read()

        if cam.generation != last_gen:
            tracks.clear()
            coco_cache = []
            view["cx"] = None
            last_gen = cam.generation
            if cam.active is not None:
                log_event("system", f"Camera connected: source {cam.active!r}")

        if not ok:
            jpg = to_jpeg(placeholder(cam.error or "Connecting to camera …"))
            stats["drones"], stats["objects"], stats["target"] = [], [], None
            zoom_jpeg = clean_jpeg = None
            if jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.25)
            continue

        frame_idx += 1
        raw = frame.copy()

        coco_dets, drone_dets = detect(frame, frame_idx)
        enrollment_step(raw, drone_dets, frame_idx)
        update_tracks(raw, drone_dets, frame_idx)

        for d in coco_dets:
            draw_label(frame, d["box"], f"{d['label']} {d['conf']:.0%}",
                       COLOURS[d["kind"]], 2 if d["kind"] == "aerial" else 1)

        drone_info, target_id, target = [], None, None
        for tid, t in tracks.items():
            if not t["matched"]:
                continue
            confirmed = is_confirmed(t)
            draw_label(frame, t["box"], track_caption(t), track_colour(t), 3)
            drone_info.append({"id": tid, "label": t["label"], "pending": not confirmed,
                               "name": t["name"], "score": round(t["score"], 3),
                               "zoomed": bool(t.get("zoomed"))})
            if target is None or t["conf"] > target["conf"]:
                target_id, target = tid, t

        if target is not None:
            zoom_jpeg, clean_jpeg = make_target_view(raw, target_id, target)
            stats["target"] = {"id": target_id,
                               "label": target["label"] if is_confirmed(target) else "analyzing",
                               "name": target["name"], "score": round(target["score"], 3)}
        else:
            zoom_jpeg = clean_jpeg = None
            stats["target"] = None

        fps_counter += 1
        if time.time() - t_fps >= 1.0:
            stats["fps"] = fps_counter / (time.time() - t_fps)
            fps_counter, t_fps = 0, time.time()
        overlay_text(frame, stats["fps"])

        stats["objects"] = [{"label": d["label"], "confidence": round(d["conf"], 2), "kind": d["kind"]}
                            for d in coco_dets]
        stats["drones"] = drone_info

        shown = apply_view_zoom(frame, target)
        jpg = to_jpeg(shown)
        if jpg:
            latest_jpeg = jpg
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"


# ── Dashboard page ───────────────────────────────────────────────────────────

PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Anti-Drone Command Dashboard</title>
<style>
  :root {
    --bg:#0a0e14; --panel:#101720; --panel2:#151e29; --line:#1f2b3a;
    --text:#d9e2ec; --muted:#7a8ca0; --accent:#22d3a6;
    --friend:#22c55e; --foe:#ef4444; --analyzing:#38bdf8; --info:#38bdf8;
  }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--text); min-height:100vh;
         font:14px/1.45 "Segoe UI", system-ui, -apple-system, Roboto, sans-serif; }
  .hidden { display:none !important; }

  .topbar { display:flex; align-items:center; gap:16px; padding:10px 24px; flex-wrap:wrap;
            background:var(--panel); border-bottom:1px solid var(--line); position:sticky; top:0; z-index:5; }
  .brand { display:flex; align-items:center; gap:10px; font-weight:700; letter-spacing:2px; font-size:15px; }
  .brand svg { width:26px; height:26px; color:var(--accent); }
  .brand small { color:var(--muted); font-weight:400; letter-spacing:1px; font-size:11px; display:block; }
  .spacer { flex:1; }
  .pill { display:flex; align-items:center; gap:7px; padding:5px 12px; background:var(--panel2);
          border:1px solid var(--line); border-radius:999px; font-size:12px; color:var(--muted); }
  .pill b { color:var(--text); font-weight:600; }
  .dot { width:8px; height:8px; border-radius:50%; background:var(--muted); }
  .dot.ok { background:var(--friend); box-shadow:0 0 8px var(--friend); }
  .dot.bad { background:var(--foe); box-shadow:0 0 8px var(--foe); }

  .tabs { display:flex; gap:4px; margin-left:12px; }
  .tabs button { background:none; border:none; color:var(--muted); font:inherit; font-size:13px; font-weight:600;
                 letter-spacing:.5px; padding:9px 16px; border-radius:6px; cursor:pointer; display:flex; align-items:center; gap:8px; }
  .tabs button:hover { color:var(--text); background:var(--panel2); }
  .tabs button.active { color:#04130e; background:var(--accent); }
  .badge { background:var(--foe); color:#fff; font-size:11px; font-weight:700; border-radius:999px; padding:0 7px; min-width:18px; text-align:center; }

  .layout { display:grid; grid-template-columns:minmax(0,1fr) 380px; gap:16px; padding:16px 24px; max-width:1700px; margin:0 auto; }
  .col { display:flex; flex-direction:column; gap:16px; min-width:0; }
  .page { max-width:1500px; margin:0 auto; padding:16px 24px 32px; }
  @media (max-width:1100px) { .layout { grid-template-columns:1fr; } }

  .card { background:var(--panel); border:1px solid var(--line); border-radius:10px; overflow:hidden; }
  .card-head { display:flex; align-items:center; gap:10px; padding:11px 16px; border-bottom:1px solid var(--line);
               font-size:11px; letter-spacing:1.5px; color:var(--muted); font-weight:600; text-transform:uppercase; }
  .card-body { padding:14px 16px; }

  .live { display:flex; align-items:center; gap:6px; color:var(--foe); font-weight:700; }
  .live .dot { background:var(--foe); animation:pulse 1.4s infinite; }
  @keyframes pulse { 50% { opacity:.25; } }
  .video-wrap { background:#000; display:flex; justify-content:center; align-items:center; min-height:300px; }
  .video-wrap img { display:block; width:100%; max-height:70vh; object-fit:contain; }
  .legend { display:flex; gap:16px; flex-wrap:wrap; padding:10px 16px; border-top:1px solid var(--line);
            font-size:12px; color:var(--muted); }
  .legend span { display:flex; align-items:center; gap:6px; }
  .sw { width:10px; height:10px; border-radius:2px; }

  .btn { background:var(--panel2); color:var(--text); border:1px solid var(--line); border-radius:6px;
         padding:7px 14px; font:inherit; font-size:13px; cursor:pointer; transition:.15s; }
  .btn:hover { border-color:var(--accent); color:var(--accent); }
  .btn.primary { background:var(--accent); color:#04130e; border-color:var(--accent); font-weight:600; }
  .btn.primary:hover { filter:brightness(1.1); color:#04130e; }
  .btn.danger:hover { border-color:var(--foe); color:var(--foe); }
  .btn:disabled { opacity:.45; cursor:not-allowed; }
  .btn.sm { padding:3px 9px; font-size:12px; }
  input[type=text], input[type=url] { background:var(--bg); color:var(--text); border:1px solid var(--line);
         border-radius:6px; padding:8px 12px; font:inherit; width:100%; }
  input:focus { outline:none; border-color:var(--accent); }
  .seg { display:inline-flex; background:var(--bg); border:1px solid var(--line); border-radius:8px; padding:3px; gap:3px; }
  .seg button { background:none; border:none; color:var(--muted); padding:6px 14px; border-radius:5px;
                font:inherit; font-size:13px; cursor:pointer; }
  .seg button:hover { color:var(--text); }
  .seg button.active { background:var(--accent); color:#04130e; font-weight:600; }
  .seg.friendfoe button.active[data-v=friend] { background:var(--friend); }
  .seg.friendfoe button.active[data-v=foe] { background:var(--foe); color:#fff; }
  .toolbar { margin-left:auto; display:flex; gap:8px; align-items:center; }

  .camrow { display:flex; align-items:center; gap:14px; flex-wrap:wrap; padding:12px 16px; border-top:1px solid var(--line); }
  .camrow .lbl { font-size:11px; letter-spacing:1.5px; color:var(--muted); font-weight:600; }
  .camstatus { font-size:12px; color:var(--muted); display:flex; align-items:center; gap:7px; }
  .urlrow { display:flex; gap:8px; padding:0 16px 12px; }
  .chips { display:flex; gap:8px; flex-wrap:wrap; padding:0 16px 12px; align-items:center; }
  .chip { background:var(--panel2); border:1px solid var(--line); border-radius:6px; padding:5px 12px;
          font-size:12px; cursor:pointer; color:var(--text); }
  .chip:hover { border-color:var(--accent); }
  .chip.active { border-color:var(--accent); color:var(--accent); }
  .chip small { color:var(--muted); margin-left:6px; }
  .help { font-size:12px; color:var(--muted); padding:0 16px 12px; }

  .tiles { display:grid; grid-template-columns:repeat(3,1fr); gap:10px; }
  .tile { background:var(--panel2); border:1px solid var(--line); border-radius:8px; padding:12px; text-align:center; }
  .tile .n { font-size:30px; font-weight:700; line-height:1.1; }
  .tile .t { font-size:11px; letter-spacing:1.5px; color:var(--muted); margin-top:2px; }
  .tile.friend .n { color:var(--friend); } .tile.foe .n { color:var(--foe); } .tile.analyzing .n { color:var(--analyzing); }
  .tile.alert { border-color:var(--foe); box-shadow:0 0 14px rgba(239,68,68,.35); animation:pulse 1.2s infinite; }

  .row { display:flex; align-items:center; gap:10px; padding:8px 0; border-bottom:1px solid var(--line); font-size:13px; }
  .row:last-child { border-bottom:none; }
  .row.click { cursor:pointer; }
  .row.click:hover { background:var(--panel2); }
  .row .r { margin-left:auto; color:var(--muted); font-size:12px; }
  .tag { font-size:10px; font-weight:700; letter-spacing:1px; padding:2px 8px; border-radius:4px; white-space:nowrap; }
  .tag.friend { background:rgba(34,197,94,.15); color:var(--friend); }
  .tag.foe { background:rgba(239,68,68,.15); color:var(--foe); }
  .tag.analyzing { background:rgba(56,189,248,.15); color:var(--analyzing); }
  .tag.system { background:rgba(122,140,160,.18); color:var(--muted); }
  .empty { color:#4a586a; font-size:13px; padding:6px 0; }
  .scroll { max-height:260px; overflow-y:auto; }
  .time { color:var(--muted); font-variant-numeric:tabular-nums; font-size:12px; }

  .field { margin-bottom:12px; }
  .field > label { display:block; font-size:11px; letter-spacing:1.5px; color:var(--muted); margin-bottom:6px; font-weight:600; }
  .bar { height:8px; background:var(--bg); border:1px solid var(--line); border-radius:99px; overflow:hidden; }
  .bar > div { height:100%; width:0; background:var(--accent); transition:width .3s; }
  .hint { font-size:12px; color:var(--muted); margin-top:6px; min-height:18px; }
  input[type=range] { width:100%; accent-color:var(--accent); }
  .btns { display:flex; gap:8px; }
  .btns .btn { flex:1; }

  .target { display:flex; flex-direction:column; align-items:center; gap:10px; }
  .target img { width:100%; max-width:320px; border-radius:6px; background:#000; display:block; }
  .switch { display:flex; align-items:center; gap:10px; font-size:13px; cursor:pointer; }
  .switch input { accent-color:var(--accent); width:16px; height:16px; }
  #identout { white-space:pre-wrap; font:12px/1.5 "Segoe UI", system-ui, sans-serif; background:var(--bg);
              border:1px solid var(--line); border-radius:6px; padding:10px; width:100%;
              max-height:220px; overflow-y:auto; }
  .aitag { font-size:10px; color:var(--muted); letter-spacing:1px; width:100%; }

  .tbl-wrap { overflow-x:auto; }
  .tbl { width:100%; border-collapse:collapse; font-size:13px; }
  .tbl th { text-align:left; font-size:11px; letter-spacing:1.2px; color:var(--muted); padding:8px 10px;
            border-bottom:1px solid var(--line); text-transform:uppercase; white-space:nowrap; }
  .tbl td { padding:8px 10px; border-bottom:1px solid var(--line); vertical-align:middle; }
  .tbl tr.click { cursor:pointer; }
  .tbl tr.click:hover { background:var(--panel2); }
  .sub { color:var(--muted); font-size:11px; }
  .thumb { width:64px; height:48px; object-fit:cover; border-radius:4px; border:1px solid var(--foe); display:block; background:#000; }
  .stack { display:flex; flex-direction:column; gap:16px; }
  .logbar { display:flex; align-items:center; gap:14px; flex-wrap:wrap; padding:12px 16px; border-bottom:1px solid var(--line); }

  .modal { position:fixed; inset:0; background:rgba(0,0,0,.78); display:flex; align-items:center; justify-content:center; z-index:20; }
  .modal-box { background:var(--panel); border:1px solid var(--line); border-radius:10px; width:min(920px,94vw);
               max-height:94vh; overflow:auto; padding:14px; display:flex; flex-direction:column; gap:12px; }
  .modal-head { display:flex; align-items:center; gap:12px; flex-wrap:wrap; }
  .modal-head b { font-size:14px; display:flex; align-items:center; gap:8px; }
  .modal img { width:100%; max-height:62vh; object-fit:contain; background:#000; border-radius:6px; }
  .meta { display:grid; grid-template-columns:repeat(auto-fill,minmax(170px,1fr)); gap:10px; }
  .meta div { background:var(--panel2); border:1px solid var(--line); border-radius:6px; padding:8px 10px; }
  .meta small { display:block; font-size:10px; letter-spacing:1.2px; color:var(--muted); text-transform:uppercase; }

  #toast { position:fixed; bottom:22px; left:50%; transform:translateX(-50%); background:var(--panel2);
           border:1px solid var(--line); padding:10px 18px; border-radius:8px; opacity:0; pointer-events:none; transition:.25s; z-index:30; }
  #toast.show { opacity:1; }
  #toast.foe { border-color:var(--foe); color:#fecaca; }
</style>
</head>
<body>

<header class="topbar">
  <div class="brand">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
      <circle cx="5" cy="5" r="2.5"/><circle cx="19" cy="5" r="2.5"/><circle cx="5" cy="19" r="2.5"/><circle cx="19" cy="19" r="2.5"/>
      <path d="M7 7l10 10M17 7L7 17"/><circle cx="12" cy="12" r="1.5"/>
    </svg>
    <div>ANTI-DRONE<small>FRIEND / FOE COMMAND DASHBOARD</small></div>
  </div>
  <nav class="tabs" id="tabs">
    <button data-tab="live" class="active">Live</button>
    <button data-tab="registry">Registry</button>
    <button data-tab="log">Event Log <span class="badge hidden" id="logbadge">0</span></button>
    <button data-tab="notify">Notify</button>
    <button data-tab="objects">Objects</button>
  </nav>
  <div class="spacer"></div>
  <button class="btn sm" id="sound">Sound: ON</button>
  <div class="pill"><span class="dot" id="sysdot"></span><b id="sysstate">Connecting</b></div>
  <div class="pill">FPS <b id="fps">0.0</b></div>
  <div class="pill">Compute <b id="dev">-</b></div>
  <div class="pill">Registered <b id="regcount">0</b></div>
</header>

<!-- ───────── LIVE TAB ───────── -->
<section class="tab" id="tab-live">
<div class="layout">
  <div class="col">
    <div class="card">
      <div class="card-head">
        <span class="live"><span class="dot"></span>LIVE</span>
        <span>Surveillance Feed</span>
        <div class="toolbar">
          <button class="btn sm" id="snap">Snapshot</button>
          <button class="btn sm" id="full">Fullscreen</button>
        </div>
      </div>
      <div class="video-wrap" id="vwrap"><img id="feed" src="/video_feed" alt="Live feed"/></div>
      <div class="legend">
        <span><i class="sw" style="background:var(--friend)"></i>Friend</span>
        <span><i class="sw" style="background:var(--foe)"></i>Foe</span>
        <span><i class="sw" style="background:var(--analyzing)"></i>Analyzing (zoom + verify)</span>
        <span><i class="sw" style="background:#ffa000"></i>Aerial object</span>
        <span><i class="sw" style="background:#aaa"></i>Other object</span>
        <span>[Z] = confirmed by zoom check</span>
      </div>
      <div class="camrow">
        <span class="lbl">CAMERA SOURCE</span>
        <div class="seg seg-cam">
          <button data-src="0">Laptop webcam</button>
          <button data-src="1">Device 1</button>
          <button data-src="url">IP stream</button>
        </div>
        <button class="btn sm" id="scan">Scan devices</button>
        <span class="camstatus"><span class="dot" id="camdot"></span><span id="camtext">-</span></span>
      </div>
      <div class="chips hidden" id="chips"></div>
      <div class="urlrow hidden" id="urlrow">
        <input type="url" id="url" placeholder="http://PHONE_IP:8080/video"/>
        <button class="btn primary" id="urlgo">Connect</button>
      </div>
      <div class="help">DroidCam: open DroidCam Client on the PC and press Connect first, then click Scan devices and pick the device that appears. Or use IP stream, e.g. http://PHONE_IP:4747/video (DroidCam) or http://PHONE_IP:8080/video (IP Webcam).</div>
    </div>

    <div class="card">
      <div class="card-head">Recent Events <span style="margin-left:auto;text-transform:none;letter-spacing:0">click one for details</span></div>
      <div class="card-body scroll" id="recent" style="max-height:230px"><div class="empty">No events yet</div></div>
    </div>
  </div>

  <div class="col">
    <div class="card">
      <div class="card-head">Threat Overview</div>
      <div class="card-body">
        <div class="tiles">
          <div class="tile friend"><div class="n" id="nf">0</div><div class="t">FRIEND</div></div>
          <div class="tile foe" id="tilefoe"><div class="n" id="nx">0</div><div class="t">FOE</div></div>
          <div class="tile analyzing"><div class="n" id="na">0</div><div class="t">ANALYZING</div></div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">Target View (Auto-Zoom)</div>
      <div class="card-body target">
        <img id="zoomimg" class="hidden" alt="Zoomed target"/>
        <div class="empty" id="zoomempty">No target. Zooms in automatically when a drone is detected.</div>
        <button class="btn" id="ident">Identify drone (Gemini)</button>
        <pre id="identout" class="hidden"></pre>
        <div class="aitag hidden" id="aitag">AI GUESS. CAN BE WRONG FOR TOY / CUSTOM DRONES.</div>
        <label class="switch"><input type="checkbox" id="viewzoom"/> Zoom main feed on target</label>
      </div>
    </div>

    <div class="card">
      <div class="card-head">Live Drones</div>
      <div class="card-body scroll" id="drones" style="max-height:170px"><div class="empty">No drones in view</div></div>
    </div>

    <div class="card">
      <div class="card-head">Add Drone to List</div>
      <div class="card-body">
        <div class="field"><label>DRONE NAME</label><input type="text" id="name" placeholder="e.g. DJI Mini 3"/></div>
        <div class="field"><label>CLASSIFY AS</label>
          <div class="seg friendfoe" id="lblseg">
            <button class="active" data-v="friend">Friend</button>
            <button data-v="foe">Foe</button>
          </div>
        </div>
        <div class="bar"><div id="pbar"></div></div>
        <div class="hint" id="hint">Keep the drone in view, then press Start.</div>
        <div class="btns" style="margin-top:8px">
          <button class="btn primary" id="start">Start Enrollment</button>
          <button class="btn danger" id="cancel" disabled>Cancel</button>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">Detection Settings</div>
      <div class="card-body">
        <div class="field" style="margin-bottom:0">
          <label>FRIEND MATCH THRESHOLD: <span id="thv" style="color:var(--text)">0.70</span></label>
          <input type="range" id="th" min="0.30" max="0.95" step="0.01" value="0.70"/>
          <div class="hint">A drone must match a registered friend at least this well, otherwise it is a FOE. Higher = stricter.</div>
        </div>
      </div>
    </div>
  </div>
</div>
</section>

<!-- ───────── REGISTRY TAB ───────── -->
<section class="tab hidden" id="tab-registry">
<div class="page">
  <div class="card">
    <div class="card-head">Registered Drones <span id="regsummary" style="margin-left:auto;text-transform:none;letter-spacing:0"></span></div>
    <div class="tbl-wrap">
      <table class="tbl">
        <thead><tr><th>Class</th><th>Name</th><th>Samples</th><th></th></tr></thead>
        <tbody id="regbody"><tr><td colspan="4" class="empty">No drones registered</td></tr></tbody>
      </table>
    </div>
    <div class="help" style="padding-top:12px">To add a drone, use "Add Drone to List" on the Live tab. Any drone that does not match a registered friend is treated as a foe.</div>
  </div>
</div>
</section>

<!-- ───────── EVENT LOG TAB ───────── -->
<section class="tab hidden" id="tab-log">
<div class="page">
  <div class="card">
    <div class="card-head">Event Log</div>
    <div class="logbar">
      <div class="seg" id="logfilter">
        <button data-f="all" class="active">All</button>
        <button data-f="foe">Foe</button>
        <button data-f="friend">Friend</button>
        <button data-f="system">System</button>
      </div>
      <span class="sub" id="logcount"></span>
      <div class="toolbar"><button class="btn sm danger" id="logclear">Clear log</button></div>
    </div>
    <div class="tbl-wrap">
      <table class="tbl">
        <thead><tr>
          <th>Time</th><th>Class</th><th>Drone</th><th>Identity</th><th>Match</th><th>Confidence</th>
          <th>Size (px)</th><th>Range</th><th>Position</th><th>Snapshot</th>
        </tr></thead>
        <tbody id="logbody"><tr><td colspan="10" class="empty">No events yet</td></tr></tbody>
      </table>
    </div>
    <div class="help" style="padding-top:12px">Click a row to open its snapshot and details. Foe snapshots are also saved in the foe_snapshots folder next to the script.</div>
  </div>
</div>
</section>

<!-- ───────── OBJECTS TAB ───────── -->
<section class="tab hidden" id="tab-notify">
<div class="page stack">
  <div class="card">
    <div class="card-head">Telegram Alerts <span id="nstate" style="margin-left:auto;text-transform:none;letter-spacing:0"></span></div>
    <div class="card-body">
      <div class="hint hidden" id="nsetup" style="margin:0 0 10px;color:var(--foe)">
        Bot token not set. In Telegram, message @BotFather and send /newbot to get a token. Then set the
        TELEGRAM_BOT_TOKEN environment variable and restart the app.
      </div>
      <label class="switch"><input type="checkbox" id="nenabled"/> Send a Telegram alert (with the foe snapshot) when a FOE is confirmed</label>
      <div class="hint">Each person gets at most one alert every <span id="ncool">-</span> seconds.</div>
    </div>
  </div>

  <div class="card">
    <div class="card-head">People to Notify</div>
    <div class="tbl-wrap">
      <table class="tbl">
        <thead><tr><th>Name</th><th>Chat ID</th><th>Alerts</th><th></th></tr></thead>
        <tbody id="nbody"><tr><td colspan="4" class="empty">No one added yet</td></tr></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="card-head">Add Person</div>
    <div class="card-body">
      <div class="field"><label>NAME</label><input type="text" id="nname" placeholder="e.g. Security desk"/></div>
      <div class="field"><label>TELEGRAM CHAT ID</label><input type="text" id="nchat" placeholder="e.g. 123456789"/></div>
      <div class="btns">
        <button class="btn primary" id="nadd">Add person</button>
        <button class="btn" id="nfind">Find people who messaged the bot</button>
      </div>
      <div class="hint">The person must open your bot in Telegram and press Start first. Then click Find, pick them, and press Add person.</div>
    </div>
    <div class="chips" id="nfound"></div>
  </div>
</div>
</section>

<section class="tab hidden" id="tab-objects">
<div class="page">
  <div class="card">
    <div class="card-head">Detected Objects</div>
    <div class="card-body" id="objs"><div class="empty">Nothing detected</div></div>
  </div>
</div>
</section>

<!-- ───────── EVENT DETAIL MODAL ───────── -->
<div id="modal" class="modal hidden">
  <div class="modal-box">
    <div class="modal-head">
      <b id="mtitle"></b>
      <div class="seg" id="mseg">
        <button data-v="image" class="active">Zoomed</button>
        <button data-v="full">Full frame</button>
      </div>
      <div class="toolbar"><button class="btn sm" id="mclose">Close</button></div>
    </div>
    <img id="mimg" class="hidden" alt="Snapshot"/>
    <div class="meta" id="mmeta"></div>
  </div>
</div>

<div id="toast"></div>

<script>
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

async function api(path, body) {
  const r = await fetch(path, {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body || {})});
  let d = {}; try { d = await r.json(); } catch(e) {}
  if (!r.ok || d.ok === false) toast(d.error || 'Request failed');
  return d;
}
let toastTimer;
function toast(msg, kind) {
  const t = $('toast'); t.textContent = msg; t.className = 'show' + (kind ? ' ' + kind : '');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove('show'), 3500);
}

/* ── Tabs ── */
let activeTab = 'live', unseen = 0;
function updateBadge() {
  $('logbadge').textContent = unseen;
  $('logbadge').classList.toggle('hidden', unseen === 0);
}
function showTab(t) {
  activeTab = t;
  document.querySelectorAll('.tab').forEach(s => s.classList.toggle('hidden', s.id !== 'tab-' + t));
  document.querySelectorAll('#tabs button').forEach(b => b.classList.toggle('active', b.dataset.tab === t));
  if (t === 'log') { unseen = 0; updateBadge(); }
  if (t === 'notify') loadNotify();
}
document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => showTab(b.dataset.tab));

/* ── Sound ── */
let audioCtx = null, soundOn = true;
try { soundOn = localStorage.getItem('sound') !== 'off'; } catch(e) {}
function ensureAudio() {
  if (!audioCtx) { try { audioCtx = new (window.AudioContext || window.webkitAudioContext)(); } catch(e) {} }
  if (audioCtx && audioCtx.state === 'suspended') audioCtx.resume();
}
document.addEventListener('click', ensureAudio);
function beep() {
  if (!soundOn) return;
  ensureAudio();
  if (!audioCtx) return;
  const t0 = audioCtx.currentTime;
  [880, 620].forEach((f, i) => {
    const o = audioCtx.createOscillator(), g = audioCtx.createGain(), s = t0 + i * 0.17;
    o.type = 'square'; o.frequency.value = f;
    g.gain.setValueAtTime(0.0001, s);
    g.gain.exponentialRampToValueAtTime(0.12, s + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0001, s + 0.15);
    o.connect(g); g.connect(audioCtx.destination);
    o.start(s); o.stop(s + 0.16);
  });
}
function paintSound() { $('sound').textContent = 'Sound: ' + (soundOn ? 'ON' : 'OFF'); }
$('sound').onclick = () => {
  soundOn = !soundOn;
  try { localStorage.setItem('sound', soundOn ? 'on' : 'off'); } catch(e) {}
  paintSound();
  if (soundOn) { ensureAudio(); beep(); }
};
paintSound();

/* ── Camera switch ── */
document.querySelectorAll('.seg-cam button').forEach(b => b.onclick = async () => {
  const s = b.dataset.src;
  if (s === 'url') { $('urlrow').classList.toggle('hidden'); return; }
  $('urlrow').classList.add('hidden');
  await api('/api/camera', {source: parseInt(s)});
  toast('Switching camera …');
});
$('urlgo').onclick = async () => {
  const u = $('url').value.trim();
  if (u) { await api('/api/camera', {source: u}); toast('Connecting to stream …'); }
};
$('scan').onclick = async () => {
  $('scan').disabled = true; $('scan').textContent = 'Scanning …';
  try {
    const d = await (await fetch('/api/camera/scan')).json();
    const c = $('chips'); c.classList.remove('hidden');
    c.innerHTML = d.devices.length
      ? d.devices.map(x => `<button class="chip" data-idx="${x.index}">Device ${x.index}<small>${esc(x.status)}</small></button>`).join('')
      : '<span class="empty">No camera devices found. Is DroidCam Client connected?</span>';
  } catch(e) { toast('Scan failed'); }
  $('scan').disabled = false; $('scan').textContent = 'Scan devices';
};
$('chips').addEventListener('click', async e => {
  const b = e.target.closest('[data-idx]');
  if (b) { await api('/api/camera', {source: parseInt(b.dataset.idx)}); toast('Switching camera …'); }
});

/* ── Enrollment ── */
let label = 'friend';
document.querySelectorAll('#lblseg button').forEach(b => b.onclick = () => {
  label = b.dataset.v;
  document.querySelectorAll('#lblseg button').forEach(x => x.classList.toggle('active', x === b));
});
$('start').onclick = async () => {
  const name = $('name').value.trim();
  if (!name) { toast('Enter a drone name first'); $('name').focus(); return; }
  await api('/api/enroll', {name, label});
};
$('cancel').onclick = () => api('/api/enroll/cancel');

$('regbody').addEventListener('click', e => {
  const b = e.target.closest('[data-del]');
  if (b && confirm('Remove "' + b.dataset.del + '" from the registry?')) api('/api/delete', {name: b.dataset.del});
});

/* ── Settings ── */
let thInit = false, vzInit = false;
$('th').addEventListener('input', e => $('thv').textContent = parseFloat(e.target.value).toFixed(2));
$('th').addEventListener('change', e => api('/api/threshold', {value: parseFloat(e.target.value)}));
$('viewzoom').addEventListener('change', e => api('/api/viewzoom', {enabled: e.target.checked}));

$('snap').onclick = () => { window.location = '/api/snapshot'; };
$('full').onclick = () => { const w = $('vwrap'); document.fullscreenElement ? document.exitFullscreen() : w.requestFullscreen(); };
$('feed').onerror = () => setTimeout(() => { $('feed').src = '/video_feed?' + Date.now(); }, 2000);

/* ── Gemini identify ── */
let identFor = null;
$('ident').onclick = async () => {
  $('ident').disabled = true; $('ident').textContent = 'Identifying …';
  const d = await api('/api/identify');
  if (d.text) {
    $('identout').textContent = d.text;
    $('identout').classList.remove('hidden'); $('aitag').classList.remove('hidden');
    identFor = d.tid;
  }
  $('ident').disabled = false; $('ident').textContent = 'Identify drone (Gemini)';
};

/* ── Event log ── */
let evs = [], lastMax = null, lastSeq = null, filter = 'all';
const kindTag = k => `<span class="tag ${esc(k)}">${esc(k).toUpperCase()}</span>`;
const snapUrl = f => '/snaps/' + encodeURIComponent(f);

function rowHtml(e) {
  const time = `<td><div>${esc(e.t)}</div><div class="sub">${esc((e.ts || '').slice(0, 10))}</div></td>`;
  if (e.kind === 'system') return `<tr>${time}<td>${kindTag('system')}</td><td colspan="8">${esc(e.text)}</td></tr>`;
  const sz = e.size || [0, 0];
  const ident = e.name ? esc(e.name) : 'Unregistered';
  const match = e.name ? Math.round((e.score || 0) * 100) + '%' : '-';
  const thumb = e.image ? `<img class="thumb" loading="lazy" src="${snapUrl(e.image)}" alt=""/>` : '-';
  return `<tr class="click" data-eid="${e.id}">${time}<td>${kindTag(e.kind)}</td><td>#${e.tid}</td><td>${ident}</td>
    <td>${match}</td><td>${Math.round((e.conf || 0) * 100)}%${e.zoomed ? ' [Z]' : ''}</td>
    <td>${sz[0]}&times;${sz[1]}</td><td>${esc(e.rng || '-')}</td><td>${esc(e.pos || '-')}</td><td>${thumb}</td></tr>`;
}
function renderLog() {
  const list = evs.filter(e => filter === 'all' || e.kind === filter);
  $('logcount').textContent = list.length + ' of ' + evs.length + ' events';
  $('logbody').innerHTML = list.length ? list.map(rowHtml).join('')
    : '<tr><td colspan="10" class="empty">No events</td></tr>';
}
function renderRecent() {
  $('recent').innerHTML = evs.length ? evs.slice(0, 8).map(e => {
    const txt = e.kind === 'system' ? e.text : 'Drone #' + e.tid + ' \u00b7 ' + (e.name || 'Unregistered');
    return `<div class="row ${e.kind === 'system' ? '' : 'click'}" ${e.kind === 'system' ? '' : 'data-eid="' + e.id + '"'}>
      <span class="time">${esc(e.t)}</span>${kindTag(e.kind)}<span>${esc(txt)}</span></div>`;
  }).join('') : '<div class="empty">No events yet</div>';
}
async function loadEvents() {
  let list;
  try { list = (await (await fetch('/api/events')).json()).events; } catch(e) { return; }
  evs = list;
  const newMax = list.reduce((m, e) => Math.max(m, e.id), lastMax === null ? 0 : lastMax);
  if (lastMax !== null) {
    const fresh = list.filter(e => e.id > lastMax && e.kind === 'foe');
    if (fresh.length) {
      beep();
      toast('FOE detected: drone #' + fresh[0].tid + (fresh.length > 1 ? ' (+' + (fresh.length - 1) + ' more)' : ''), 'foe');
      if (activeTab !== 'log') { unseen += fresh.length; updateBadge(); }
    }
  }
  lastMax = newMax;
  renderLog(); renderRecent();
}
document.querySelectorAll('#logfilter button').forEach(b => b.onclick = () => {
  filter = b.dataset.f;
  document.querySelectorAll('#logfilter button').forEach(x => x.classList.toggle('active', x === b));
  renderLog();
});
$('logclear').onclick = async () => {
  if (confirm('Clear the event log? Saved snapshots stay on disk.')) { await api('/api/events/clear'); await loadEvents(); }
};

/* ── Event detail modal ── */
let modalEv = null, modalView = 'image';
function paintModal() {
  const e = modalEv; if (!e) return;
  const f = modalView === 'image' ? e.image : e.full;
  if (f) { $('mimg').src = snapUrl(f); $('mimg').classList.remove('hidden'); } else { $('mimg').classList.add('hidden'); }
  document.querySelectorAll('#mseg button').forEach(b => b.classList.toggle('active', b.dataset.v === modalView));
  $('mseg').classList.toggle('hidden', !(e.image && e.full));
  $('mtitle').innerHTML = kindTag(e.kind) + ' Drone #' + e.tid + ' &middot; ' + esc(e.ts);
  const sz = e.size || [0, 0];
  const items = [
    ['Identity', e.name || 'Unregistered'],
    ['Match score', e.name ? Math.round((e.score || 0) * 100) + '%' : '-'],
    ['Detection confidence', Math.round((e.conf || 0) * 100) + '%'],
    ['Zoom-verified', e.zoomed ? 'Yes' : 'No'],
    ['Size', sz[0] + ' \u00d7 ' + sz[1] + ' px'],
    ['Range (est.)', e.rng || '-'],
    ['Position in frame', e.pos || '-'],
    ['Camera source', e.camera || '-'],
  ];
  $('mmeta').innerHTML = items.map(([k, v]) => `<div><small>${esc(k)}</small>${esc(v)}</div>`).join('');
}
function openModal(id) {
  modalEv = evs.find(e => e.id === id);
  if (!modalEv || modalEv.kind === 'system') return;
  modalView = modalEv.image ? 'image' : 'full';
  paintModal(); $('modal').classList.remove('hidden');
}
function closeModal() { $('modal').classList.add('hidden'); }
document.addEventListener('click', e => {
  const r = e.target.closest('[data-eid]');
  if (r) openModal(parseInt(r.dataset.eid));
});
$('mclose').onclick = closeModal;
$('modal').addEventListener('click', e => { if (e.target === $('modal')) closeModal(); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeModal(); });
document.querySelectorAll('#mseg button').forEach(b => b.onclick = () => { modalView = b.dataset.v; paintModal(); });

/* ── Status refresh ── */
/* ── Telegram alerts ── */
async function loadNotify() {
  let d;
  try { d = await (await fetch('/api/notify')).json(); } catch(e) { return; }
  $('nsetup').classList.toggle('hidden', d.configured);
  $('nstate').textContent = !d.configured ? 'Bot token missing' : (d.enabled ? 'Active' : 'Paused');
  $('nenabled').checked = d.enabled;
  $('nenabled').disabled = !d.configured;
  $('ncool').textContent = d.cooldown;
  $('nbody').innerHTML = d.contacts.length ? d.contacts.map(c =>
    `<tr><td>${esc(c.name)}</td><td>${esc(c.chat_id)}</td>
     <td><label class="switch"><input type="checkbox" data-ntoggle="${esc(c.chat_id)}" ${c.enabled ? 'checked' : ''}/> On</label></td>
     <td style="text-align:right"><button class="btn sm" data-ntest="${esc(c.chat_id)}">Send test</button>
       <button class="btn sm danger" data-nremove="${esc(c.chat_id)}">Remove</button></td></tr>`).join('')
    : '<tr><td colspan="4" class="empty">No one added yet</td></tr>';
}
$('nenabled').addEventListener('change', async e => {
  await api('/api/notify/enabled', {enabled: e.target.checked});
  loadNotify();
});
$('nbody').addEventListener('click', async e => {
  const t = e.target.closest('[data-ntest]'), r = e.target.closest('[data-nremove]');
  if (t) {
    t.disabled = true;
    const d = await api('/api/notify/test', {chat_id: t.dataset.ntest});
    t.disabled = false;
    if (d.ok) toast('Test message sent');
  }
  if (r && confirm('Remove this person from alerts?')) {
    await api('/api/notify/remove', {chat_id: r.dataset.nremove});
    loadNotify();
  }
});
$('nbody').addEventListener('change', e => {
  const c = e.target.closest('[data-ntoggle]');
  if (c) api('/api/notify/contact/toggle', {chat_id: c.dataset.ntoggle, enabled: c.checked});
});
$('nadd').onclick = async () => {
  const chat_id = $('nchat').value.trim(), name = $('nname').value.trim();
  if (!chat_id) { toast('Enter a chat ID, or use "Find people" first'); return; }
  const d = await api('/api/notify/contact', {chat_id, name});
  if (d.ok) { $('nchat').value = ''; $('nname').value = ''; $('nfound').innerHTML = ''; loadNotify(); toast('Person added'); }
};
$('nfind').onclick = async () => {
  $('nfind').disabled = true;
  const d = await api('/api/notify/discover');
  $('nfind').disabled = false;
  if (!d.ok) return;
  $('nfound').innerHTML = d.chats.length
    ? d.chats.map(c => `<button class="chip" data-nchat="${esc(c.chat_id)}" data-nname="${esc(c.name)}">${esc(c.name)}<small>${esc(c.chat_id)}</small></button>`).join('')
    : '<span class="empty">No messages found. Ask the person to open the bot and press Start, then try again.</span>';
};
$('nfound').addEventListener('click', e => {
  const b = e.target.closest('[data-nchat]');
  if (b) { $('nchat').value = b.dataset.nchat; $('nname').value = b.dataset.nname; }
});

let wasEnrolling = false;
async function refresh() {
  let d;
  try { d = await (await fetch('/api/stats')).json(); }
  catch(e) { $('sysdot').className = 'dot bad'; $('sysstate').textContent = 'Offline'; return; }

  const camOk = d.camera.active !== null && d.camera.active !== undefined;
  $('sysdot').className = 'dot ' + (camOk ? 'ok' : 'bad');
  $('sysstate').textContent = camOk ? 'Online' : 'No camera';
  $('fps').textContent = d.fps.toFixed(1);
  $('dev').textContent = d.device.toUpperCase();
  $('regcount').textContent = d.registry.length;

  if (d.event_seq !== lastSeq) { lastSeq = d.event_seq; loadEvents(); }

  const a = d.camera.active;
  document.querySelectorAll('.seg-cam button').forEach(b => {
    const s = b.dataset.src;
    b.classList.toggle('active', s === 'url' ? typeof a === 'string' : (typeof a === 'number' && String(a) === s));
  });
  document.querySelectorAll('#chips .chip').forEach(c => c.classList.toggle('active', typeof a === 'number' && String(a) === c.dataset.idx));
  $('camdot').className = 'dot ' + (camOk ? 'ok' : 'bad');
  $('camtext').textContent = d.camera.error ? d.camera.error
      : camOk ? ('Connected: ' + (typeof a === 'number' ? 'device ' + a : a)) : 'Connecting …';

  const cnt = {friend:0, foe:0, analyzing:0};
  d.drones.forEach(x => { cnt[x.pending ? 'analyzing' : x.label]++; });
  $('nf').textContent = cnt.friend; $('nx').textContent = cnt.foe; $('na').textContent = cnt.analyzing;
  $('tilefoe').classList.toggle('alert', cnt.foe > 0);

  if (d.target) {
    $('zoomimg').src = '/api/zoom?' + Date.now();
    $('zoomimg').classList.remove('hidden'); $('zoomempty').classList.add('hidden');
  } else {
    $('zoomimg').classList.add('hidden'); $('zoomempty').classList.remove('hidden');
  }
  $('ident').disabled = !d.target;
  if (!d.target || d.target.id !== identFor) { $('identout').classList.add('hidden'); $('aitag').classList.add('hidden'); }

  $('drones').innerHTML = d.drones.length ? d.drones.map(x => {
    const tag = x.pending ? 'analyzing' : x.label;
    const who = x.pending ? 'Zooming &amp; verifying &hellip;' : (x.name ? esc(x.name) : 'Unregistered');
    const pct = (!x.pending && x.name) ? ' &middot; ' + (x.score * 100).toFixed(0) + '%' : '';
    return `<div class="row"><span class="tag ${tag}">${tag.toUpperCase()}</span><span>${who}</span>
      <span class="r">#${x.id}${x.zoomed ? ' [Z]' : ''}${pct}</span></div>`;
  }).join('') : '<div class="empty">No drones in view</div>';

  const nF = d.registry.filter(x => x.label === 'friend').length;
  $('regsummary').textContent = nF + ' friend, ' + (d.registry.length - nF) + ' foe';
  $('regbody').innerHTML = d.registry.length ? d.registry.map(x =>
    `<tr><td><span class="tag ${x.label}">${x.label.toUpperCase()}</span></td><td>${esc(x.name)}</td>
     <td>${x.samples}</td><td style="text-align:right"><button class="btn sm danger" data-del="${esc(x.name)}">Remove</button></td></tr>`).join('')
    : '<tr><td colspan="4" class="empty">No drones registered</td></tr>';

  const oc = {}; d.objects.forEach(o => oc[o.label] = (oc[o.label] || 0) + 1);
  const keys = Object.keys(oc);
  $('objs').innerHTML = keys.length ? keys.map(k =>
    `<div class="row"><span>${esc(k)}</span><span class="r">&times;${oc[k]}</span></div>`).join('')
    : '<div class="empty">Nothing detected</div>';

  const e = d.enroll;
  $('pbar').style.width = (e.active ? e.count / e.target * 100 : 0) + '%';
  $('start').disabled = e.active; $('cancel').disabled = !e.active;
  if (e.active) $('hint').textContent = `Enrolling "${e.name}": ${e.count}/${e.target}. Move the drone around slowly.`;
  else if (wasEnrolling) $('hint').textContent = 'Done. Drone saved to the registry.';
  wasEnrolling = e.active;

  if (!thInit) { $('th').value = d.threshold; $('thv').textContent = d.threshold.toFixed(2); thInit = true; }
  if (!vzInit) { $('viewzoom').checked = d.view_zoom; vzInit = true; }
}
setInterval(refresh, 500); refresh();
</script>
</body>
</html>
"""

# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return Response(PAGE, mimetype="text/html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/stats")
def api_stats():
    with state_lock:
        reg = [{"name": n, "label": v["label"], "samples": int(len(v["emb"]))} for n, v in registry.items()]
        thr = threshold
    return jsonify({
        **stats,
        "registry": reg,
        "threshold": thr,
        "device": device,
        "view_zoom": view["enabled"],
        "camera": {"active": cam.active, "requested": cam.requested, "error": cam.error},
        "event_seq": event_seq,
        "enroll": {"active": enroll["active"], "name": enroll["name"],
                   "count": enroll["count"], "target": ENROLL_SAMPLES},
    })


@app.route("/api/events")
def api_events():
    with event_lock:
        items = list(events)
    return jsonify(events=items[::-1])


@app.route("/api/events/clear", methods=["POST"])
def api_events_clear():
    with event_lock:
        events.clear()
        try:
            open(EVENTS_FILE, "w").close()
        except OSError:
            pass
    return jsonify(ok=True)


@app.route("/snaps/<path:filename>")
def snaps(filename):
    return send_from_directory(SNAP_DIR, filename)


@app.route("/api/identify", methods=["POST"])
def api_identify():
    if gemini is None:
        return jsonify(ok=False, error="Gemini off: pip install google-genai, set GEMINI_API_KEY, restart"), 400
    target, jpg = stats["target"], clean_jpeg
    if target is None or jpg is None:
        return jsonify(ok=False, error="No target in view"), 400
    tid = target["id"]
    if tid not in identify_cache:
        try:
            identify_cache[tid] = identify_drone(jpg)
        except Exception as e:
            return jsonify(ok=False, error=f"Gemini error: {e}"), 502
        log_event("system", f"Identified drone #{tid} via Gemini")
    return jsonify(ok=True, text=identify_cache[tid], tid=tid)


@app.route("/api/camera", methods=["POST"])
def api_camera():
    src = (request.get_json() or {}).get("source")
    if isinstance(src, bool):
        return jsonify(ok=False, error="Invalid camera source"), 400
    if isinstance(src, str):
        s = src.strip()
        if s.isdigit():
            src = int(s)
        elif s.lower().startswith(("http://", "https://", "rtsp://")):
            src = s
        else:
            return jsonify(ok=False, error="Enter a valid http:// or rtsp:// stream URL"), 400
    elif not isinstance(src, int):
        return jsonify(ok=False, error="Invalid camera source"), 400
    cam.request(src)
    return jsonify(ok=True)


@app.route("/api/camera/scan")
def api_camera_scan():
    """Probe camera indices so DroidCam / external cams can be found."""
    found = []
    for i in range(SCAN_MAX_INDEX):
        if cam.active == i:
            found.append({"index": i, "status": "active"})
            continue
        cap = cv2.VideoCapture(i, backend_for(i))
        if cap.isOpened():
            ok = False
            for _ in range(4):
                ok, _frame = cap.read()
                if ok:
                    break
                time.sleep(0.1)
            found.append({"index": i, "status": "ready" if ok else "no signal"})
        cap.release()
    return jsonify(devices=found)


@app.route("/api/viewzoom", methods=["POST"])
def api_viewzoom():
    view["enabled"] = bool((request.get_json() or {}).get("enabled"))
    view["cx"] = None
    return jsonify(ok=True)


@app.route("/api/zoom")
def api_zoom():
    if zoom_jpeg is None:
        return Response(status=404)
    return Response(zoom_jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.route("/api/enroll", methods=["POST"])
def api_enroll():
    data = request.get_json() or {}
    name, label = data.get("name", "").strip(), data.get("label", "friend")
    if not name or label not in ("friend", "foe"):
        return jsonify(ok=False, error="Name and label are required"), 400
    enroll.update(active=True, name=name, label=label, count=0, buffer=[])
    log_event("system", f"Enrollment started: '{name}' as {label.upper()}")
    return jsonify(ok=True)


@app.route("/api/enroll/cancel", methods=["POST"])
def api_enroll_cancel():
    enroll.update(active=False, buffer=[], count=0)
    log_event("system", "Enrollment cancelled")
    return jsonify(ok=True)


@app.route("/api/delete", methods=["POST"])
def api_delete():
    name = (request.get_json() or {}).get("name")
    with state_lock:
        registry.pop(name, None)
        save_registry()
    log_event("system", f"Removed '{name}' from registry")
    return jsonify(ok=True)


@app.route("/api/threshold", methods=["POST"])
def api_threshold():
    global threshold
    with state_lock:
        threshold = float((request.get_json() or {}).get("value", MATCH_THRESHOLD))
    return jsonify(ok=True)


@app.route("/api/notify")
def api_notify():
    with notify_lock:
        contacts = [{"chat_id": k, "name": v["name"], "enabled": v.get("enabled", True)}
                    for k, v in notify_cfg["contacts"].items()]
        enabled = notify_cfg["enabled"]
    return jsonify(configured=bool(TELEGRAM_TOKEN), enabled=enabled,
                   contacts=contacts, cooldown=NOTIFY_COOLDOWN)


@app.route("/api/notify/enabled", methods=["POST"])
def api_notify_enabled():
    with notify_lock:
        notify_cfg["enabled"] = bool((request.get_json() or {}).get("enabled"))
        save_notify()
    return jsonify(ok=True)


@app.route("/api/notify/contact", methods=["POST"])
def api_notify_add():
    d = request.get_json() or {}
    cid, name = str(d.get("chat_id", "")).strip(), str(d.get("name", "")).strip()
    if not re.fullmatch(r"-?\d{1,20}", cid):
        return jsonify(ok=False, error="Chat ID must be a number (use Find people to get it)"), 400
    name = (name or f"Chat {cid}")[:60]
    with notify_lock:
        notify_cfg["contacts"][cid] = {"name": name, "enabled": True}
        save_notify()
    log_event("system", f"Alert contact added: {name}")
    return jsonify(ok=True)


@app.route("/api/notify/contact/toggle", methods=["POST"])
def api_notify_toggle():
    d = request.get_json() or {}
    cid = str(d.get("chat_id", ""))
    with notify_lock:
        if cid in notify_cfg["contacts"]:
            notify_cfg["contacts"][cid]["enabled"] = bool(d.get("enabled"))
            save_notify()
    return jsonify(ok=True)


@app.route("/api/notify/remove", methods=["POST"])
def api_notify_remove():
    cid = str((request.get_json() or {}).get("chat_id", ""))
    with notify_lock:
        gone = notify_cfg["contacts"].pop(cid, None)
        notify_last.pop(cid, None)
        save_notify()
    if gone:
        log_event("system", f"Alert contact removed: {gone['name']}")
    return jsonify(ok=True)


@app.route("/api/notify/test", methods=["POST"])
def api_notify_test():
    cid = str((request.get_json() or {}).get("chat_id", ""))
    with notify_lock:
        contact = notify_cfg["contacts"].get(cid)
    if contact is None:
        return jsonify(ok=False, error="Unknown contact"), 404
    ok, err = tg_send(cid, "Test alert from the Anti-Drone dashboard. If you can read this, "
                           "you will receive foe alerts here.")
    if not ok:
        return jsonify(ok=False, error=f"Telegram error: {err}"), 502
    return jsonify(ok=True)


@app.route("/api/notify/discover", methods=["POST"])
def api_notify_discover():
    """List people who recently messaged the bot, so their chat ID doesn't have to be typed in."""
    ok, err, res = tg_call("getUpdates", data={"limit": 100, "timeout": 0})
    if not ok:
        return jsonify(ok=False, error=f"Telegram error: {err}"), 502
    seen = {}
    for u in res or []:
        chat = (u.get("message") or {}).get("chat")
        if not chat or "id" not in chat:
            continue
        name = (" ".join(p for p in (chat.get("first_name"), chat.get("last_name")) if p)
                or chat.get("title") or chat.get("username") or "Unknown")
        seen[str(chat["id"])] = name
    return jsonify(ok=True, chats=[{"chat_id": k, "name": v} for k, v in seen.items()])


@app.route("/api/snapshot")
def api_snapshot():
    if latest_jpeg is None:
        return jsonify(ok=False, error="No frame yet"), 404
    name = time.strftime("snapshot-%Y%m%d-%H%M%S.jpg")
    return Response(latest_jpeg, mimetype="image/jpeg",
                    headers={"Content-Disposition": f"attachment; filename={name}"})


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n  Anti-Drone System — Stage 9 (Telegram alerts)")
    print("  Telegram: " + ("ready" if TELEGRAM_TOKEN else "TELEGRAM_BOT_TOKEN not set (alerts off)"))
    print("  Open http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)