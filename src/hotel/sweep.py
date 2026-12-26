"""Follow a blind camera sweep in the picture and detect a full circle.

How far one mouse count turns the camera depends on the player's sensitivity,
and the player may move the mouse as well, so neither elapsed time nor a number
of turns proves that a room was searched.  This tracker measures every turn
from the image: consecutive frames give a signed horizontal displacement, and
the circle is complete once the view has travelled far enough in one direction
*and* matches a view seen earlier in the same sweep.

``ok`` offers template matching only, which cannot measure an arbitrary scene's
displacement, so this uses OpenCV's SIFT and homography directly.  It reads
frames and never sends input.

Thresholds come from a recorded 61-frame sweep of a real 1920x1080 hotel room
(32 turns per circle): neighbouring views kept 50-176 geometric inliers, the
view one circle later 106-223, and views without overlap at most 14.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SCALE = 0.5
FRAME_WIDTH = 1920
# Reference-frame boxes.  The wall band avoids the repeating floor tiles; the
# HUD corners and the player stay fixed on screen and would report "no motion".
BAND = (8, 8, 1912, 524)
EXCLUDED = ((0, 0, 330, 350), (1760, 0, 1920, 100), (450, 300, 850, 524))
MAX_FEATURES = 1200
MIN_FEATURES = 40
RATIO = 0.75
LINK_INLIERS = 20
CLOSURE_INLIERS = 30
# More than half a circle at the game's field of view, so the opposite wall of
# a symmetric room cannot pass for the starting one.
MIN_CIRCLE_TRAVEL = FRAME_WIDTH * 1.5
# A clear picture matches long before the camera is back; wait until the views
# nearly coincide so everything in between was in front of the camera.
MAX_CLOSURE_OFFSET = 600
KEYFRAME_SPACING = 350
# Overlap is reliable up to roughly this displacement per turn.
TARGET_TURN_PIXELS = 180
FIRST_STEP = 600
MAX_STEP = 1800
MIN_STEP = 8


@dataclass(frozen=True)
class _Features:
    points: np.ndarray
    descriptors: np.ndarray


def _mask() -> np.ndarray:
    height, width = round(1080 * SCALE), round(FRAME_WIDTH * SCALE)
    mask = np.zeros((height, width), dtype=np.uint8)
    left, top, right, bottom = (round(v * SCALE) for v in BAND)
    mask[top:bottom, left:right] = 255
    for box in EXCLUDED:
        left, top, right, bottom = (round(v * SCALE) for v in box)
        mask[top:bottom, left:right] = 0
    return mask


class SweepTracker:
    """Accumulate the measured rotation of one sweep in one room."""

    def __init__(self):
        self._sift = cv2.SIFT_create(MAX_FEATURES, contrastThreshold=0.02)
        self._clahe = cv2.createCLAHE(4.0, (8, 8))
        self._matcher = cv2.BFMatcher()
        self._mask = _mask()
        self.step = FIRST_STEP
        self._step_cap = MAX_STEP
        self.restart()

    def restart(self):
        """Forget the travelled angle; the next frame starts a new circle."""
        self.travel = 0.0
        self.tracking = False
        self.complete = False
        self._previous = None
        self._keyframes: list[tuple[float, _Features]] = []

    # ---- image -----------------------------------------------------------
    def _features(self, frame) -> _Features | None:
        if not isinstance(frame, np.ndarray) or frame.shape[:2] != (1080, 1920):
            return None
        gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=SCALE, fy=SCALE,
                           interpolation=cv2.INTER_AREA)
        points, descriptors = self._sift.detectAndCompute(
            self._clahe.apply(small), self._mask)
        if descriptors is None or len(points) < MIN_FEATURES:
            return None
        return _Features(np.float32([p.pt for p in points]), descriptors)

    def _shift(self, before: _Features, after: _Features, inliers: int):
        """Horizontal scene displacement in reference pixels, or ``None``."""
        pairs = [
            pair[0]
            for pair in self._matcher.knnMatch(
                before.descriptors, after.descriptors, k=2)
            if len(pair) == 2 and pair[0].distance < RATIO * pair[1].distance
        ]
        if len(pairs) < inliers:
            return None
        source = before.points[[m.queryIdx for m in pairs]]
        target = after.points[[m.trainIdx for m in pairs]]
        matrix, kept = cv2.findHomography(source, target, cv2.RANSAC, 3)
        if matrix is None or int(kept.sum()) < inliers:
            return None
        # A pure camera turn keeps the picture upright and about as large.
        probe = matrix @ np.array(
            [[280, 130, 1], [680, 130, 1], [480, 40, 1], [480, 220, 1],
             [480, 130, 1]], dtype=float).T
        if np.any(np.abs(probe[2]) < 1e-6):
            return None
        x, y = probe[:2] / probe[2]
        if not (200 < x[1] - x[0] < 900 and 90 < y[3] - y[2] < 360
                and abs(y[1] - y[0]) < 90):
            return None
        return float(x[4] - 480) / SCALE

    # ---- sweep -----------------------------------------------------------
    def observe(self, frame, *, turned: int = 0, final: bool = True) -> bool:
        """Add one frame; return whether it links to the previous one.

        ``turned`` is the mouse count just sent, used only to choose the next
        step.  With ``final=False`` an unlinked frame is ignored so the caller
        can retry with a fresh one; otherwise the circle starts over from it,
        because an unknown part of the room was skipped.
        """
        current = self._features(frame)
        if current is None:
            if final:
                self.restart()
            return False
        if self._previous is None:
            self._begin(current)
            return True
        shift = self._shift(self._previous, current, LINK_INLIERS)
        if shift is None:
            if final:
                if turned:
                    self._step_cap = max(MIN_STEP, abs(turned) // 2)
                    self.step = min(self.step, self._step_cap)
                self.restart()
                self._begin(current)
            return False
        self.tracking = True
        # Turning right moves the scene left.
        self.travel -= shift
        self._previous = current
        if turned:
            self._adapt_step(turned, abs(shift))
        self._check_circle(current)
        if abs(self.travel - self._keyframes[-1][0]) >= KEYFRAME_SPACING:
            self._keyframes.append((self.travel, current))
        return True

    def _begin(self, features: _Features):
        self._previous = features
        self._keyframes = [(0.0, features)]

    def _adapt_step(self, turned: int, moved: float):
        # At most double per turn: a frame taken while the camera still moves
        # understates the sensitivity.
        wanted = abs(turned) * TARGET_TURN_PIXELS / max(moved, 1.0)
        wanted = min(wanted, abs(turned) * 2, self._step_cap)
        self.step = max(MIN_STEP, int(wanted))

    def _check_circle(self, current: _Features):
        for travel, features in self._keyframes:
            if abs(self.travel - travel) < MIN_CIRCLE_TRAVEL:
                continue
            offset = self._shift(features, current, CLOSURE_INLIERS)
            if offset is not None and abs(offset) <= MAX_CLOSURE_OFFSET:
                self.complete = True
                return
