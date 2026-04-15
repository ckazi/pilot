# L2 Spoiler Autopilot

Computer vision bot for the Spoiler class in Lineage 2 (Asterios server).
Works by capturing the game screen and emulating mouse/keyboard input — **no
client injection**.

> **Disclaimer:** This is an educational project for learning computer vision
> and automation techniques. Use at your own risk.

## Features

- **Mob detection** — finds mobs by white name-text (OpenCV) or custom YOLOv8 model
- **Full combat cycle** — Spoil → Attack → Sweep → Loot
- **Waypoint navigation** — walks a predefined route through catacombs
- **HP/MP monitoring** — reads bars via colour filtering, auto-heals when low
- **Safety** — pauses when other players detected, AFK pauses, death detection
- **Debug overlay** — transparent window showing what the bot sees
- **Human-like input** — Bezier mouse curves, randomised timings

## Requirements

- Windows 10/11 (for DirectInput and `win32gui`)
- Python 3.10+
- Lineage 2 client running in windowed mode

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure your UI coordinates and hotkeys
#    Edit config/settings.yaml and config/skills.yaml

# 3. Run the bot
python main.py

# 4. (Optional) Record a custom route
python main.py --record-route --route-output config/my_route.json
```

## Configuration

### `config/settings.yaml`

Main configuration file — capture method, detection mode, input backend,
skill hotkeys, combat thresholds, navigation settings, and UI coordinates.

**Important:** You must adjust the `ui:` section to match your game
resolution and UI layout. The HP/MP bar positions, target window, and
minimap coordinates must be accurate for detection to work.

### `config/skills.yaml`

Detailed skill configuration with cast times and cooldowns.

### `config/route_catacombs.json`

Waypoints for the catacomb route. Use `--record-route` to create your own.

## Architecture

```
capture/          Screen capture (mss/dxcam) and window management
vision/           Computer vision — HP bars, mob detection, loot, minimap
input/            Mouse (Bezier curves) and keyboard (randomised timing)
brain/            FSM state machine, combat logic, navigation, safety
overlay/          Debug overlay (tkinter transparent window)
training/         YOLOv8 dataset collection and training utilities
config/           YAML/JSON configuration files
```

### FSM States

```
IDLE → SEARCHING → TARGETING → SPOILING → ATTACKING → SWEEPING → LOOTING
         ↑                                                          |
         └──────────────────────────────────────────────────────────┘
         ↕
       MOVING (no mobs found → walk to next waypoint)
       SAFETY (other player detected → pause)
       DEAD   (character died → stop)
```

## Detection Modes

### OpenCV (default)

No training needed. Detects mobs by finding white name-text via thresholding
and morphological operations. Works immediately but is less accurate than YOLO.

### YOLOv8 (advanced)

Requires a custom-trained model. Steps:

1. Collect screenshots: `python training/screenshot_collector.py`
2. Annotate in CVAT/LabelImg (see `training/annotate_guide.md`)
3. Train: `python training/train_yolo.py --epochs 100`
4. Set `detection.mode: yolov8` in `settings.yaml`

## Testing Individual Modules

Each module can be tested independently:

```bash
# Test screen capture
python -c "
from capture.window_manager import WindowManager
from capture.screen_capture import ScreenCapture
import cv2
wm = WindowManager('Lineage 2')
wm.find()
cap = ScreenCapture(wm)
frame = cap.grab()
cv2.imshow('Frame', frame)
cv2.waitKey(0)
"

# Test HP bar reading
python -c "
from config.config_loader import Config
from capture.window_manager import WindowManager
from capture.screen_capture import ScreenCapture
from vision.hp_bar_reader import HPBarReader
cfg = Config()
wm = WindowManager()
wm.find()
cap = ScreenCapture(wm)
hp = HPBarReader(cfg)
frame = cap.grab()
bars = hp.read_all(frame)
for name, bar in bars.items():
    print(f'{name}: {bar.percent:.1f}%')
"

# Test mob detection
python -c "
from config.config_loader import Config
from capture.window_manager import WindowManager
from capture.screen_capture import ScreenCapture
from vision.mob_detector import MobDetector
import cv2
cfg = Config()
wm = WindowManager()
wm.find()
cap = ScreenCapture(wm)
det = MobDetector(cfg)
frame = cap.grab()
mobs = det.detect(frame)
for m in mobs:
    x1, y1, x2, y2 = m.bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
cv2.imshow('Mobs', frame)
cv2.waitKey(0)
"
```

## Logs

Logs are written to `logs/bot_YYYY-MM-DD.log` with automatic rotation (10 MB)
and 7-day retention.
