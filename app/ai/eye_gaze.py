"""
Eye gaze detector using MediaPipe Face Mesh Iris landmarks.

Calibrated for realistic LAPTOP EXAM conditions:
  - Webcam is ABOVE the screen, so natural downward gaze is NORMAL
  - Small eye shifts while reading are NORMAL
  - Only clear, consistent off-screen movement should flag as suspicious

Design decisions:
  - Wider thresholds tuned for real usage (not lab conditions)
  - Vertical baseline offset to account for natural downward viewing angle
  - Per-instance rolling buffer (N frames) for temporal smoothing
  - Combined h/v score so diagonal glances don't double-trigger
"""
import cv2
import numpy as np
from collections import deque
from typing import Optional, Tuple, List

from mediapipe.python.solutions import face_mesh as mp_face_mesh


# ---------------------------------------------------------------------------
# Iris landmark indices  (require refine_landmarks=True)
# ---------------------------------------------------------------------------
LEFT_IRIS  = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

# Full eye outline landmarks (upper + lower lid) — used for stable eye-height
# Left eye: upper lid 386,385,384,398 | lower lid 374,373,390,388
LEFT_EYE_UPPER  = [386, 385, 384, 398]
LEFT_EYE_LOWER  = [374, 373, 390, 388]

# Eye corner landmarks (inner, outer)
LEFT_EYE_CORNERS  = [362, 263]
RIGHT_EYE_CORNERS = [133, 33]

# Right eye outline for vertical measurement
RIGHT_EYE_UPPER = [159, 158, 157, 173]
RIGHT_EYE_LOWER = [145, 144, 163, 153]

# ---------------------------------------------------------------------------
# Tuned thresholds — calibrated for laptop exam conditions
#
# Why these values?
#   Old HORIZONTAL=0.12 was far too tight (any reading saccade was "cheating").
#   Typical natural eye movement while reading covers ±0.20–0.25 of eye width.
#   Setting H=0.28 means only clear off-screen looks trigger detection.
#
#   Vertical:
#   - Webcam is ABOVE the screen, so the iris sits naturally BELOW center.
#   - VERTICAL_BASELINE offsets the zero-point downward to account for this.
#   - Only upward gaze (away from screen toward ceiling) or extreme downward
#     (reading paper notes below desk level) should flag.
# ---------------------------------------------------------------------------
HORIZONTAL_THRESHOLD = 0.35    # wider range to allow broader center focal points
VERTICAL_THRESHOLD   = 0.35    # wider range for vertical tolerance
VERTICAL_BASELINE    = 0.12    # increased bias to account for various lab camera placements

# Smoothing: how many consecutive frames must agree before flagging
SMOOTHING_WINDOW     = 7       # frames in rolling buffer (increased for stability)
SMOOTHING_MAJORITY   = 5       # must agree in at least this many frames


class EyeGazeDetector:
    """
    Iris-based gaze detector with temporal smoothing, calibrated for laptop exams.
    """

    def __init__(
        self,
        smoothing_window: int = SMOOTHING_WINDOW,
        smoothing_majority: int = SMOOTHING_MAJORITY,
    ):
        self._smoothing_window   = smoothing_window
        self._smoothing_majority = smoothing_majority
        # Rolling buffer of raw per-frame directions
        self._direction_buffer: deque = deque(maxlen=smoothing_window)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _landmarks_to_px(self, landmarks, ids: List[int], w: int, h: int) -> np.ndarray:
        return np.array(
            [(landmarks[i].x * w, landmarks[i].y * h) for i in ids],
            dtype=np.float32,
        )

    def _iris_center(self, landmarks, iris_ids: List[int], w: int, h: int) -> np.ndarray:
        return self._landmarks_to_px(landmarks, iris_ids, w, h).mean(axis=0)

    def _eye_bbox(self, landmarks, upper_ids, lower_ids, w, h):
        """Return (top_y, bot_y, left_x, right_x) of the eye region."""
        upper_pts = self._landmarks_to_px(landmarks, upper_ids, w, h)
        lower_pts = self._landmarks_to_px(landmarks, lower_ids, w, h)
        all_pts   = np.vstack([upper_pts, lower_pts])
        top_y  = all_pts[:, 1].min()
        bot_y  = all_pts[:, 1].max()
        left_x = all_pts[:, 0].min()
        right_x= all_pts[:, 0].max()
        return top_y, bot_y, left_x, right_x

    def _compute_raw_direction(
        self, landmarks, w: int, h: int
    ) -> Tuple[str, float, float]:
        """Compute gaze direction for a single frame. Returns (direction, h_ratio, v_ratio)."""

        # --- Iris centres ---
        left_iris  = self._iris_center(landmarks, LEFT_IRIS,  w, h)
        right_iris = self._iris_center(landmarks, RIGHT_IRIS, w, h)

        # --- Horizontal ratio (averaged across both eyes) ---
        l_inner = np.array([landmarks[LEFT_EYE_CORNERS[0]].x  * w,
                             landmarks[LEFT_EYE_CORNERS[0]].y  * h])
        l_outer = np.array([landmarks[LEFT_EYE_CORNERS[1]].x  * w,
                             landmarks[LEFT_EYE_CORNERS[1]].y  * h])
        r_inner = np.array([landmarks[RIGHT_EYE_CORNERS[0]].x * w,
                             landmarks[RIGHT_EYE_CORNERS[0]].y * h])
        r_outer = np.array([landmarks[RIGHT_EYE_CORNERS[1]].x * w,
                             landmarks[RIGHT_EYE_CORNERS[1]].y * h])

        l_eye_w = np.linalg.norm(l_outer - l_inner) + 1e-6
        r_eye_w = np.linalg.norm(r_outer - r_inner) + 1e-6

        l_h_ratio = (left_iris[0]  - l_inner[0]) / l_eye_w - 0.5
        r_h_ratio = (right_iris[0] - r_inner[0]) / r_eye_w - 0.5
        h_ratio   = (l_h_ratio + r_h_ratio) / 2.0

        # --- Vertical ratio (full eye bounding box, averaged left+right) ---
        l_top, l_bot, _, _ = self._eye_bbox(
            landmarks, LEFT_EYE_UPPER, LEFT_EYE_LOWER, w, h)
        r_top, r_bot, _, _ = self._eye_bbox(
            landmarks, RIGHT_EYE_UPPER, RIGHT_EYE_LOWER, w, h)

        l_eye_h = abs(l_bot - l_top) + 1e-6
        r_eye_h = abs(r_bot - r_top) + 1e-6

        # v_ratio > 0 → iris below centre → looking down
        l_v_ratio = (left_iris[1]  - l_top) / l_eye_h - 0.5
        r_v_ratio = (right_iris[1] - r_top) / r_eye_h - 0.5
        v_ratio   = (l_v_ratio + r_v_ratio) / 2.0

        # Apply laptop camera bias: shift natural "center" downward
        # so that slightly-below-center iris = still "center" classification
        v_ratio_adjusted = v_ratio - VERTICAL_BASELINE

        # --- Classify ---
        direction = "center"
        if   h_ratio >  HORIZONTAL_THRESHOLD: direction = "looking_right_gaze"
        elif h_ratio < -HORIZONTAL_THRESHOLD: direction = "looking_left_gaze"
        elif v_ratio_adjusted < -VERTICAL_THRESHOLD: direction = "looking_up_gaze"
        elif v_ratio_adjusted >  VERTICAL_THRESHOLD: direction = "looking_down_gaze"

        return direction, round(float(h_ratio), 3), round(float(v_ratio), 3)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_from_landmarks(
        self, landmarks, w: int, h: int
    ) -> Tuple[Optional[str], Optional[float], Optional[float]]:
        """
        Detect gaze direction from provided landmarks, with temporal smoothing.
        Returns:
            (smoothed_direction, h_ratio, v_ratio)
            All None if landmarks are skipped (handled out of loop).
        """
        if not landmarks:
            self._direction_buffer.clear()
            return None, None, None

        direction, h_ratio, v_ratio = self._compute_raw_direction(landmarks, w, h)

        # Push into rolling buffer
        self._direction_buffer.append(direction)

        # Smoothed verdict: only flag if the majority of recent frames agree
        smoothed = self._smoothed_direction()

        return smoothed, h_ratio, v_ratio

    def reset_buffer(self):
        """Call this to flush the tracking buffer if faces are lost."""
        self._direction_buffer.clear()

    def _smoothed_direction(self) -> str:
        """
        Return a stable direction from the rolling buffer.
        """
        if len(self._direction_buffer) < self._smoothing_majority:
            # Buffer not yet full — be conservative, report center
            return "center"

        # Count occurrences of each direction
        from collections import Counter
        counts = Counter(self._direction_buffer)

        # If a non-center direction is the majority → report it
        for direction, count in counts.most_common():
            if count >= self._smoothing_majority:
                return direction

        # No clear majority → center
        return "center"

    def close(self):
        pass # No resources to close
