# Anti-Drone Friend/Foe Detection System

A real-time drone monitoring system that watches a live camera feed, finds drones with a custom-trained YOLO model, zooms in on each one, and decides whether it is a **friend** (registered, authorised drone) or a **foe** (any other drone). Every confirmed foe produces a snapshot, an event-log entry, a dashboard alert sound and a Telegram message with the photo. Everything is operated from a Flask web dashboard.

> There is no "unknown" class. A drone that does not match the registry is treated as a foe.

---

## Features

- **Custom drone detector:** YOLO model trained on 1,000+ labelled drone images (`best.pt`).
- **Zoom-then-classify:** small or distant targets are cropped, enlarged and re-checked before classification, and a 2x2 tile scan searches for far-away drones.
- **Friend/foe matching without retraining:** DINOv2-small image embeddings are compared with a registry of drones using cosine similarity. A new drone is added by capturing about 100 samples from the camera.
- **Tracking and voting:** each drone gets an ID, and a label is confirmed only after 3 agreeing votes (window of 8), which avoids false alarms from a single frame.
- **False-detection rejection:** a second, general YOLO model (`yolov8n.pt`) recognises everyday objects so they are not mistaken for drones.
- **Foe snapshots:** a zoomed crop and the annotated full frame are saved for every confirmed foe.
- **Structured event log:** time, friend/foe, drone number, name, match score, size, range, position and camera, with the foe images shown on click.
- **Alerts:** a short sound on the dashboard and Telegram photo messages to people you choose (20 s cooldown per person).
- **Multiple camera sources:** laptop webcam, DroidCam / phone as webcam, or an IP stream.
- **Optional AI identification:** a Gemini-based "Identify" button (optional, see Known issues).

## How it works

```
Camera frame
  -> YOLO drone detection (low confidence, 0.25)
  -> Zoom verification (crop, enlarge to 480 px, re-detect at 0.60)
  -> Tile scan for far targets (2x2 tiles, every 3rd frame when nothing is found)
  -> IoU tracker (drone IDs)
  -> DINOv2 embedding of each drone crop
  -> Cosine similarity against the registry (mean of top 3, threshold 0.70)
  -> Voting (3 of the last 8)
  -> FRIEND or FOE
  -> Foe: snapshot + event log + dashboard sound + Telegram alert
```

## Dashboard

| Tab | Purpose |
| --- | --- |
| **Live** | Live video with boxes, drone number and status (ANALYZING, FRIEND, FOE). Switch the camera source and change the match threshold. |
| **Registry** | Enroll new drones (about 100 samples), label them friend or foe, delete them. |
| **Event Log** | Every confirmed detection with its details. Click a foe row to see its snapshots. |
| **Notify** | Manage Telegram contacts, send a test message, and find people who have messaged the bot. |
| **Objects** | Everyday objects found by the general model, used to reject false drone detections. |

## Tech stack

| Technology | Used for |
| --- | --- |
| Python 3.10 to 3.12 | Main language |
| Flask | Web server and API |
| HTML, CSS, JavaScript | Single-page dashboard (refreshes every 500 ms) |
| OpenCV, NumPy | Video capture and image processing |
| PyTorch | Runs the neural networks on CPU or GPU |
| Ultralytics YOLO | Drone detection (`best.pt`) and general objects (`yolov8n.pt`) |
| DINOv2-small (`facebook/dinov2-small`) via Transformers | Image embeddings for matching |
| Telegram Bot API (`requests`) | Alerts with photos |
| Gemini API (`google-genai`), optional | AI identification of a target |

## Requirements

- Python 3.10 to 3.12
- A webcam, phone camera (DroidCam / IP stream) or other camera source
- Your trained model file `best.pt`
- A GPU is strongly recommended. On a laptop CPU the system runs at only about 1.5 FPS.

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. (Recommended) create a virtual environment
python -m venv venv
# Windows:  venv\Scripts\activate
# Linux/Mac: source venv/bin/activate

# 3. Install the packages
pip install flask opencv-python numpy requests torch ultralytics transformers

# Optional: only if you want the Gemini Identify feature
pip install google-genai
```

For GPU use, install the CUDA build of PyTorch from <https://pytorch.org> instead of the default one.

## Configuration

1. **Model path.** Open `app3.py` (the main script) and set `DRONE_MODEL_PATH` to where your `best.pt` is, for example:
   ```python
   DRONE_MODEL_PATH = "best.pt"
   ```
   The general model `yolov8n.pt` is downloaded automatically on first run.

2. **Telegram alerts (optional but recommended).** Create a bot with [@BotFather](https://t.me/BotFather), then set its token as an environment variable. Never put the token in the code or commit it.

   ```bash
   # Windows (open a NEW terminal afterwards, setx does not affect the current one)
   setx TELEGRAM_BOT_TOKEN "your-bot-token"

   # Linux / Mac
   export TELEGRAM_BOT_TOKEN="your-bot-token"
   ```
   Each person must send a message to your bot once. Then add them on the **Notify** tab (use "Find people" to get their chat ID).

3. **Gemini (optional).**
   ```bash
   export GEMINI_API_KEY="your-key"
   export GEMINI_MODEL="gemini-3.8-flash"   # optional, this is the default
   ```

## Run

```bash
python app3.py
```

Open <http://localhost:5000> in your browser.

## Usage

1. Open the **Live** tab and pick your camera source.
2. Open the **Registry** tab, enter a name, choose friend or foe, and start enrollment. Keep the drone in view until the roughly 100 samples are collected.
3. Fly or show the drone. A registered friend is labelled FRIEND. Any other drone becomes a FOE after 3 agreeing votes.
4. A foe triggers a beep, a snapshot, an event-log entry and a Telegram message.
5. Use the match-threshold slider on the **Live** tab to make friend matching stricter (higher) or more relaxed (lower).

## Training the drone detector

`best.pt` is a YOLO model fine-tuned on more than 1,000 drone images with bounding-box labels (one class: `drone`).

```bash
yolo detect train data=drone_dataset/data.yaml model=yolov8n.pt epochs=<N> imgsz=<SIZE>
# The best weights are saved to runs/detect/train*/weights/best.pt
```

Fill in your own values here: dataset source, train/validation split, model size, epochs and final precision, recall and mAP.

## Project structure

```
.
├── app3.py              # main application (Flask server, detection, tracking, dashboard)
├── best.pt              # trained drone detector (not always committed, see Notes)
├── yolov8n.pt           # general COCO model (auto-downloaded)
├── registry.json        # registered drones and their embeddings (created at runtime)
├── events.jsonl         # event log, one event per line (created at runtime)
├── notify.json          # Telegram contacts (created at runtime)
├── foe_snapshots/       # saved foe images (created at runtime)
└── README.md
```

## Key settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `MATCH_THRESHOLD` | 0.70 | Cosine similarity needed to be a friend |
| `TOP_K` | 3 | Score is the mean of the top 3 matches |
| `VOTE_WINDOW` / `CONFIRM_VOTES` | 8 / 3 | Votes needed to confirm FRIEND or FOE |
| `DRONE_CANDIDATE_CONF` / `DRONE_CONF` | 0.25 / 0.60 | Full-frame and zoom-check confidence |
| `ZOOM_SIZE` | 480 | Size of the enlarged crop |
| `TILE_SCAN_EVERY` / `TILE_FRAC` | 3 / 0.6 | Far-target tile scan |
| `TRACK_IOU` / `TRACK_MAX_MISSED` | 0.30 / 15 | Tracker overlap and patience |
| `ENROLL_SAMPLES` | 100 | Samples captured per enrolled drone |
| `NOTIFY_COOLDOWN` | 20 s | Minimum gap between alerts to the same person |
| `IMGSZ` | 960 | Detection size (640 is faster, 1280 is better for far targets and needs a GPU) |

## Testing

An automated test script was run against the application code: it starts the Flask app, calls its routes and feeds it prepared frames, with the heavy models and Telegram replaced by stand-ins. All 33 checks passed, covering classification, voting, tracking, the foe pipeline, storage, input validation, Telegram alerts and basic security checks (path traversal, hard-coded secrets, HTML escaping). These tests check the logic, not the accuracy of the trained model on real footage.

## Known issues and limitations

- **Speed:** about 1.5 FPS on a laptop CPU. Use a GPU (for example an RTX 3060) for real-time use.
- **No login:** the dashboard has no authentication and listens on all network interfaces (`0.0.0.0`). Use it only on a trusted network, or add a login or firewall rule before exposing it.
- **Gemini Identify:** may fail if the API key is denied (403), and the request currently has no timeout, so the button can keep spinning.
- **Camera only:** detection depends on what the camera can see, so darkness, fog or hidden drones reduce it.
- **Look-alike drones** may score above the threshold. Adjust the threshold for your setup.

## Future work

- Fix and extend AI identification (valid key, request timeout, choice of Gemini or ChatGPT).
- A signal beacon on friendly drones with a receiver, so identity, direction and distance are known even in the dark and with many drones.
- GPU acceleration, pan-tilt camera tracking, dashboard login, more alert channels (email, SMS, siren), night-vision or thermal camera, and path tracking on a map.

## Security notes

- Keep `TELEGRAM_BOT_TOKEN` and `GEMINI_API_KEY` in environment variables only. If a token is ever exposed, revoke it in BotFather and create a new one.
- Do not commit `notify.json` (it holds chat IDs), `registry.json`, `events.jsonl` or `foe_snapshots/` if they contain private data. A sample `.gitignore`:
  ```
  venv/
  __pycache__/
  notify.json
  registry.json
  events.jsonl
  foe_snapshots/
  ```
- `best.pt` can be large. Use [Git LFS](https://git-lfs.com) or a GitHub Release to share it.

## License

Add your license here (for example MIT), or state that the project is for academic use.

## Acknowledgements

[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [DINOv2 by Meta AI](https://github.com/facebookresearch/dinov2), [Hugging Face Transformers](https://github.com/huggingface/transformers), Flask, OpenCV and PyTorch.
