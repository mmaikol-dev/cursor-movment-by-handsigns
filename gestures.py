"""
Gesture recognition using MediaPipe hand landmarks.

Landmark index reference (per hand):
  0=WRIST, 1-4=THUMB, 5-8=INDEX, 9-12=MIDDLE, 13-16=RING, 17-20=PINKY
  TIP indices: 4(thumb), 8(index), 12(middle), 16(ring), 20(pinky)
  PIP indices: 3(thumb), 6(index), 10(middle), 14(ring), 18(pinky)
"""

from dataclasses import dataclass
from enum import Enum, auto
import math


class Gesture(Enum):
    NONE         = auto()  # unrecognised / resting
    MOVE         = auto()  # index up, rest down  → move cursor
    PAUSE        = auto()  # index + middle up    → freeze cursor
    LEFT_CLICK   = auto()  # pinch thumb+index    → left click
    RIGHT_CLICK  = auto()  # fist (all fingers closed) → right click
    SCROLL_UP    = auto()  # all four fingers up, thumb tucked, hand tilts up
    SCROLL_DOWN  = auto()  # all four fingers up, thumb tucked, hand tilts down


@dataclass
class GestureResult:
    gesture: Gesture
    # Normalised [0,1] tip of the pointing finger (index or middle depending on gesture)
    tip_x: float
    tip_y: float
    confidence: float = 1.0


# ── helpers ──────────────────────────────────────────────────────────────────

def _dist(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _finger_up(lm, tip: int, pip: int) -> bool:
    """True when a finger is extended (tip above PIP in image-y coords)."""
    return lm[tip].y < lm[pip].y


def _thumb_up(lm) -> bool:
    """True when thumb tip is to the left/right of thumb IP (handles both hands)."""
    return abs(lm[4].x - lm[3].x) > 0.03 and lm[4].x != lm[3].x


# ── main recogniser ──────────────────────────────────────────────────────────

class GestureRecogniser:
    """
    Stateful recogniser with hysteresis to reduce jitter.
    Call update(hand_landmarks) each frame; read .current for the result.
    """

    # Pinch threshold (normalised distance between thumb tip and index tip)
    PINCH_THRESHOLD    = 0.055
    # How many consecutive frames a gesture must hold before it's confirmed
    HOLD_FRAMES        = 3

    def __init__(self):
        self._candidate: Gesture = Gesture.NONE
        self._hold_count: int = 0
        self.current: GestureResult = GestureResult(Gesture.NONE, 0.0, 0.0)

    # ── public ────────────────────────────────────────────────────────────────

    def update(self, hand_landmarks) -> GestureResult:
        """
        hand_landmarks: list of NormalizedLandmark for ONE hand (Tasks API).
        Returns a GestureResult.
        """
        # Support both old NormalizedLandmarkList and new plain list
        lm = hand_landmarks.landmark if hasattr(hand_landmarks, "landmark") else hand_landmarks
        raw = self._classify(lm)

        # Hysteresis: confirm only after HOLD_FRAMES consecutive frames
        if raw == self._candidate:
            self._hold_count += 1
        else:
            self._candidate = raw
            self._hold_count = 1

        if self._hold_count >= self.HOLD_FRAMES:
            tip = lm[8]  # index fingertip is the control point for all gestures
            self.current = GestureResult(
                gesture=self._candidate,
                tip_x=tip.x,
                tip_y=tip.y,
            )

        return self.current

    # ── private ───────────────────────────────────────────────────────────────

    def _classify(self, lm) -> Gesture:
        index_up  = _finger_up(lm, 8,  6)
        middle_up = _finger_up(lm, 12, 10)
        ring_up   = _finger_up(lm, 16, 14)
        pinky_up  = _finger_up(lm, 20, 18)

        pinch_dist = _dist(lm[4], lm[8])

        # ── Pinch → Left Click
        if pinch_dist < self.PINCH_THRESHOLD:
            return Gesture.LEFT_CLICK

        # ── Fist → Right Click (all fingers down)
        if not index_up and not middle_up and not ring_up and not pinky_up:
            return Gesture.RIGHT_CLICK

        # ── Pause (index + middle up, ring + pinky down)
        if index_up and middle_up and not ring_up and not pinky_up:
            return Gesture.PAUSE

        # ── Scroll (all four fingers up)
        if index_up and middle_up and ring_up and pinky_up:
            # Use wrist-to-middle-tip vector to decide direction
            wrist_y = lm[0].y
            mid_tip_y = lm[12].y
            if mid_tip_y < wrist_y - 0.25:
                return Gesture.SCROLL_UP
            else:
                return Gesture.SCROLL_DOWN

        # ── Move (only index up)
        if index_up and not middle_up and not ring_up and not pinky_up:
            return Gesture.MOVE

        return Gesture.NONE
