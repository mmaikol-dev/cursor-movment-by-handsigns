"""
Mouse controller: maps normalised hand-tip coordinates to screen space,
applies smoothing, and fires click / scroll events with debounce.

Uses pynput (no tkinter dependency) for mouse control.
Screen size is detected via subprocess xdpyinfo or a fallback.
"""

import time
import subprocess
import re
from pynput.mouse import Button, Controller as _MouseController

from gestures import Gesture, GestureResult


def _get_screen_size() -> tuple[int, int]:
    """Detect primary screen resolution without tkinter."""
    try:
        out = subprocess.check_output(["xdpyinfo"], text=True)
        m = re.search(r"dimensions:\s+(\d+)x(\d+)", out)
        if m:
            return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    return 1920, 1080  # safe fallback


class MouseController:
    """
    Translates GestureResult objects into actual mouse actions.

    Smoothing:  exponential moving average on cursor position
    Debounce:   clicks and scrolls are rate-limited to avoid repeated triggers
    Dead zone:  tiny movements below a threshold are ignored (reduces jitter)
    """

    def __init__(
        self,
        screen_w: int | None = None,
        screen_h: int | None = None,
        # Camera field-of-view crop: ignore the outer N% of the frame on each side
        cam_margin: float = 0.15,
        # EMA smoothing factor (0 = frozen, 1 = raw)
        smoothing: float = 0.25,
        # Minimum pixel movement to update cursor
        dead_zone_px: float = 2.0,
        # Seconds between clicks
        click_cooldown: float = 0.6,
        # Seconds between scroll ticks
        scroll_cooldown: float = 0.12,
        # Scroll amount per tick (pixels)
        scroll_amount: int = 3,
    ):
        if screen_w is None or screen_h is None:
            screen_w, screen_h = _get_screen_size()

        self.screen_w = screen_w
        self.screen_h = screen_h
        self.cam_margin = cam_margin
        self.smoothing = smoothing
        self.dead_zone_px = dead_zone_px
        self.click_cooldown = click_cooldown
        self.scroll_cooldown = scroll_cooldown
        self.scroll_amount = scroll_amount

        self._mouse = _MouseController()

        # Smoothed cursor position (initialise to centre)
        self._sx: float = screen_w / 2
        self._sy: float = screen_h / 2

        # Timestamps for debouncing
        self._last_left_click:  float = 0.0
        self._last_right_click: float = 0.0
        self._last_scroll:      float = 0.0

        # Track last confirmed gesture to detect edges (for click debounce)
        self._last_gesture: Gesture = Gesture.NONE

    # ── public ────────────────────────────────────────────────────────────────

    @property
    def cursor_pos(self) -> tuple[float, float]:
        """Current smoothed cursor position in screen pixels."""
        return self._sx, self._sy

    def process(self, result: GestureResult) -> str:
        """
        Process one GestureResult. Moves/clicks the mouse as appropriate.
        Returns a short status string for the UI overlay.
        """
        g = result.gesture

        if g in (Gesture.MOVE, Gesture.PAUSE, Gesture.SCROLL_UP, Gesture.SCROLL_DOWN):
            tx, ty = self._map_to_screen(result.tip_x, result.tip_y)
            self._smooth(tx, ty)

        status = ""

        if g == Gesture.MOVE:
            self._move_cursor()
            status = "MOVE"

        elif g == Gesture.PAUSE:
            status = "PAUSE"

        elif g == Gesture.LEFT_CLICK:
            if self._last_gesture != Gesture.LEFT_CLICK:
                now = time.time()
                if now - self._last_left_click >= self.click_cooldown:
                    self._mouse.click(Button.left)
                    self._last_left_click = now
                    status = "LEFT CLICK"
                else:
                    status = "PINCH"
            else:
                status = "PINCH HELD"

        elif g == Gesture.RIGHT_CLICK:
            if self._last_gesture != Gesture.RIGHT_CLICK:
                now = time.time()
                if now - self._last_right_click >= self.click_cooldown:
                    self._mouse.click(Button.right)
                    self._last_right_click = now
                    status = "RIGHT CLICK"
                else:
                    status = "FIST"
            else:
                status = "FIST HELD"

        elif g == Gesture.SCROLL_UP:
            now = time.time()
            if now - self._last_scroll >= self.scroll_cooldown:
                self._mouse.scroll(0, self.scroll_amount)
                self._last_scroll = now
            status = "SCROLL UP"

        elif g == Gesture.SCROLL_DOWN:
            now = time.time()
            if now - self._last_scroll >= self.scroll_cooldown:
                self._mouse.scroll(0, -self.scroll_amount)
                self._last_scroll = now
            status = "SCROLL DOWN"

        else:
            status = "—"

        self._last_gesture = g
        return status

    # ── private ───────────────────────────────────────────────────────────────

    def _map_to_screen(self, nx: float, ny: float) -> tuple[float, float]:
        """
        Map normalised [0,1] coords (with margin crop) to screen pixels.
        Mirrors x because webcam image is typically un-mirrored in MediaPipe
        (we display flipped, so control should feel natural).
        """
        m = self.cam_margin
        rx = (nx - m) / (1 - 2 * m)
        ry = (ny - m) / (1 - 2 * m)
        rx = max(0.0, min(1.0, rx))
        ry = max(0.0, min(1.0, ry))
        rx = 1.0 - rx  # mirror
        return rx * self.screen_w, ry * self.screen_h

    def _smooth(self, tx: float, ty: float):
        a = self.smoothing
        self._sx = a * tx + (1 - a) * self._sx
        self._sy = a * ty + (1 - a) * self._sy

    def _move_cursor(self):
        cx, cy = self._mouse.position
        dx = self._sx - cx
        dy = self._sy - cy
        if abs(dx) > self.dead_zone_px or abs(dy) > self.dead_zone_px:
            self._mouse.position = (int(self._sx), int(self._sy))
