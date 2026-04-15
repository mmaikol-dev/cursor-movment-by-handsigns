"""
Hand-Gesture Mouse Controller
==============================
Run with:  python3 main.py

Controls:
  Q / ESC  — quit
  +/-      — increase / decrease smoothing
  m        — toggle mirror preview
"""

import sys
import os
import urllib.request
import cv2
import mediapipe as mp

from gestures import GestureRecogniser, Gesture
from mouse_control import MouseController, _get_screen_size
from cursor_overlay import start_overlay

# ── Configuration ─────────────────────────────────────────────────────────────

CAMERA_INDEX      = 0       # change if you have multiple webcams
FRAME_W, FRAME_H  = 640, 480
DETECTION_CONF    = 0.75
TRACKING_CONF     = 0.6
MODEL_PATH        = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
MODEL_URL         = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# ── Colours (BGR) ─────────────────────────────────────────────────────────────
COL_GREEN  = (0, 230, 80)
COL_RED    = (0, 60, 230)
COL_YELLOW = (0, 220, 220)
COL_WHITE  = (240, 240, 240)
COL_DARK   = (30, 30, 30)

GESTURE_COLOUR = {
    Gesture.NONE:        COL_WHITE,
    Gesture.MOVE:        COL_GREEN,
    Gesture.PAUSE:       COL_YELLOW,
    Gesture.LEFT_CLICK:  (80, 200, 255),
    Gesture.RIGHT_CLICK: (255, 120, 60),
    Gesture.SCROLL_UP:   (200, 255, 100),
    Gesture.SCROLL_DOWN: (100, 180, 255),
}

LEGEND = [
    ("Index up",              "Move cursor"),
    ("Index + middle up",     "Pause"),
    ("Pinch thumb+index",     "Left click"),
    ("Fist",                  "Right click"),
    ("All fingers up (high)", "Scroll up"),
    ("All fingers up (low)",  "Scroll down"),
]

# Hand skeleton connections (MediaPipe landmark indices)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),        # thumb
    (0,5),(5,6),(6,7),(7,8),        # index
    (0,9),(9,10),(10,11),(11,12),   # middle
    (0,13),(13,14),(14,15),(15,16), # ring
    (0,17),(17,18),(18,19),(19,20), # pinky
    (5,9),(9,13),(13,17),           # palm knuckles
]


# ── Model download ────────────────────────────────────────────────────────────

def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    print(f"Downloading hand landmarker model (~25 MB)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded.")
    except Exception as e:
        print(f"ERROR: could not download model: {e}", file=sys.stderr)
        print(f"Download manually from:\n  {MODEL_URL}", file=sys.stderr)
        sys.exit(1)


# ── Drawing helpers ───────────────────────────────────────────────────────────

def draw_landmarks_manual(frame, landmarks, colour=COL_GREEN):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], COL_WHITE, 2)
    for p in pts:
        cv2.circle(frame, p, 3, colour, -1)


def draw_tip_dot(frame, tip_x, tip_y, colour):
    h, w = frame.shape[:2]
    # Mirror x to match flipped preview
    px = int((1.0 - tip_x) * w)
    py = int(tip_y * h)
    cv2.circle(frame, (px, py), 10, colour, -1)
    cv2.circle(frame, (px, py), 12, COL_WHITE, 2)


def draw_cursor(frame, screen_x: float, screen_y: float, screen_w: int, screen_h: int, gesture):
    """
    Draw an arrow-style cursor on the preview, positioned to match
    where the actual mouse cursor is on screen.
    """
    h, w = frame.shape[:2]
    # Map screen coords → frame coords
    px = int((screen_x / screen_w) * w)
    py = int((screen_y / screen_h) * h)

    col = GESTURE_COLOUR.get(gesture, COL_WHITE)

    # Arrow pointer (filled polygon)
    size = 18
    pts = [
        (px,          py),           # tip
        (px,          py + size),    # bottom-left
        (px + size//3, py + size*2//3),  # inner notch
        (px + size,   py + size),    # bottom-right
    ]
    import numpy as np
    poly = np.array(pts, dtype=np.int32)
    cv2.fillPoly(frame, [poly], col)
    cv2.polylines(frame, [poly], True, COL_DARK, 1)

    # Small crosshair at the tip for precision
    cv2.line(frame, (px - 6, py), (px + 6, py), COL_DARK, 1)
    cv2.line(frame, (px, py - 6), (px, py + 6), COL_DARK, 1)


def draw_hud(frame, status: str, gesture, smoothing: float, mirrored: bool):
    h, w = frame.shape[:2]
    col = GESTURE_COLOUR.get(gesture, COL_WHITE)

    cv2.rectangle(frame, (0, 0), (w, 38), COL_DARK, -1)
    cv2.putText(frame, f"Gesture: {status}", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2)
    cv2.putText(frame, f"smooth:{smoothing:.2f}  mirror:{mirrored}",
                (w - 230, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL_WHITE, 1)

    y0 = h - len(LEGEND) * 20 - 8
    cv2.rectangle(frame, (0, y0 - 4), (310, h), COL_DARK, -1)
    for i, (hand, action) in enumerate(LEGEND):
        cv2.putText(frame, f"{hand}  ->  {action}",
                    (6, y0 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL_WHITE, 1)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ensure_model()

    screen_w, screen_h = _get_screen_size()
    print(f"Screen: {screen_w}x{screen_h}")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"ERROR: cannot open camera {CAMERA_INDEX}", file=sys.stderr)
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    # Tasks API setup
    BaseOptions          = mp.tasks.BaseOptions
    HandLandmarker       = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode    = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=DETECTION_CONF,
        min_hand_presence_confidence=DETECTION_CONF,
        min_tracking_confidence=TRACKING_CONF,
    )

    recogniser = GestureRecogniser()
    controller = MouseController(screen_w, screen_h)
    overlay    = start_overlay()

    mirror          = True
    smoothing_step  = 0.05
    status          = "—"
    current_gesture = Gesture.NONE

    print("Hand gesture controller running. Press Q or ESC to quit.")
    print("  +/-  adjust smoothing")
    print("  m    toggle mirror")

    WIN = "Hand Gesture Controller  [Q/ESC = quit]"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 320, 240)
    # Pin to top-right corner so the desktop stays fully visible
    cv2.moveWindow(WIN, screen_w - 330, 10)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("WARNING: dropped frame", file=sys.stderr)
                continue

            # MediaPipe Tasks API expects RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # Use frame timestamp for VIDEO mode
            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]  # list of NormalizedLandmark

                gesture_result  = recogniser.update(landmarks)
                status          = controller.process(gesture_result)
                current_gesture = gesture_result.gesture

                tip_col = GESTURE_COLOUR.get(current_gesture, COL_WHITE)
                draw_landmarks_manual(frame, landmarks, tip_col)
            else:
                status          = "No hand"
                current_gesture = Gesture.NONE

            if mirror:
                frame = cv2.flip(frame, 1)

            draw_hud(frame, status, current_gesture, controller.smoothing, mirror)

            # Resize to a small corner preview so the desktop stays visible
            preview = cv2.resize(frame, (320, 240))
            cv2.imshow(WIN, preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('+'):
                controller.smoothing = min(1.0, controller.smoothing + smoothing_step)
            elif key == ord('-'):
                controller.smoothing = max(0.05, controller.smoothing - smoothing_step)
            elif key == ord('m'):
                mirror = not mirror

    overlay.stop()
    cap.release()
    cv2.destroyAllWindows()
    print("Bye.")


if __name__ == "__main__":
    main()
