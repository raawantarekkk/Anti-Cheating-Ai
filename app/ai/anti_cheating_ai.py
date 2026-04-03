"""
AntiCheatingAI orchestrator.
Runs all detectors in order and returns a unified cheating verdict.

Gaze policy for laptop exams
─────────────────────────────
• Eye gaze alone is only flagged if BOTH of these conditions are met:
    1. The eye gaze detector reports a non-center direction
    2. The head pose is also at least partially off-center
       (|yaw| > HEAD_ASSIST_YAW or |pitch| > HEAD_ASSIST_PITCH)

  Rationale: With a weak eye movement alone (head still, eyes slightly shifted
  while reading a question), flagging is a false positive. Eyes naturally shift
  while reading. Only when the head also turns does it indicate true off-screen
  attention.

• The smoothing buffer inside EyeGazeDetector already requires 4/5 frames to
  agree before returning a non-center label, adding another layer of stability.
"""
import cv2
import numpy as np
import logging
from typing import Optional, Dict, Any

from mediapipe.python.solutions import face_mesh as mp_face_mesh

from .face_detector  import FaceDetector
from .head_pose      import HeadPoseEstimator
from .eye_gaze       import EyeGazeDetector
from .phone_detector import PhoneDetector

logger = logging.getLogger(__name__)


# Head pose "assist" thresholds — if head deviates at least this much,
# eye gaze is used as a co-signal to flag cheating.
# Below these values, eye gaze alone is NOT flagged (too many false positives).
HEAD_ASSIST_YAW   = 10.0   # degrees — moderate head turn
HEAD_ASSIST_PITCH = 8.0    # degrees — moderate head tilt


class AntiCheatingAI:
    """
    Orchestrates all detection modules and produces a final cheating verdict.
    Holds one instance per application lifetime (loaded at startup).
    """

    def __init__(self):
        logger.info("[AntiCheatingAI] Starting initialization of AI sub-modules...")
        logger.info(" -> Loading Face Detector (MediaPipe)...")
        self.face_detector  = FaceDetector()
        
        logger.info(" -> Loading Centralized Face Mesh Estimator (MediaPipe)...")
        self.face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        logger.info(" -> Loading Head Pose Estimator (Logic only)...")
        self.head_pose      = HeadPoseEstimator()
        
        logger.info(" -> Loading Eye Gaze Detector (Logic only)...")
        self.eye_gaze       = EyeGazeDetector()
        
        logger.info(" -> Loading Phone Detector (YOLOv8)...")
        self.phone_detector = PhoneDetector()
        logger.info("[AntiCheatingAI] All AI sub-modules loaded successfully.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Analyze a BGR numpy frame and return a structured result dict.

        Detection priority:
          1. Multiple faces  (highest confidence — impossible to ignore)
          2. No face         (student has left the frame)
          3. Head pose       (large head turn — high confidence cheating signal)
          4. Eye gaze        (only flagged when head also contributes)
          5. Phone           (object detected in frame)
        """
        h, w = frame.shape[:2]
        
        # 0. Convert color once for MediaPipe modules
        logger.info(" [AI Step] Converting frame BGR to RGB...")
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 1. Face count
        # Note: self.face_detector already does cv2.cvtColor internally, but we'll optimize that in the future or leave it for now since BlazeFace is extremely fast. If we modify face_detector to accept RGB we save one conversion.
        # But face_detector still takes BGR in its current logic. We'll let it be for safety, or we can pass frame.
        logger.info(" [AI Step] Running face detector...")
        face_count, _ = self.face_detector.detect(frame)

        if face_count > 1:
            return self._result(cheating=True, reason="multiple_faces",
                                face_count=face_count)

        if face_count == 0:
            self.eye_gaze.reset_buffer()
            return self._result(cheating=True, reason="no_face_detected",
                                face_count=0)

        # 2. Centralized Face Mesh (runs once!)
        logger.info(" [AI Step] Processing FaceMesh...")
        mesh_results = self.face_mesh.process(rgb_frame)
        
        landmarks = None
        if mesh_results.multi_face_landmarks:
            landmarks = mesh_results.multi_face_landmarks[0].landmark

        # 3. Head pose
        logger.info(" [AI Step] Estimating head pose...")
        yaw, pitch, head_direction = self.head_pose.estimate_from_landmarks(landmarks, w, h)

        head_cheating = head_direction and head_direction != "center"
        abs_yaw   = abs(yaw)   if yaw   is not None else 0.0
        abs_pitch = abs(pitch) if pitch is not None else 0.0

        if head_cheating:
            return self._result(cheating=True, reason=head_direction,
                                face_count=face_count, yaw=yaw, pitch=pitch,
                                gaze="center")

        # 4. Eye gaze — combined with head pose
        logger.info(" [AI Step] Detecting eye gaze...")
        gaze_direction, h_ratio, v_ratio = self.eye_gaze.detect_from_landmarks(landmarks, w, h)
        gaze_is_off = gaze_direction and gaze_direction != "center"

        if gaze_is_off:
            # Only flag if head also shows at least minor deviation.
            # Pure eye shift with head perfectly forward = reading, not cheating.
            head_contributes = (abs_yaw >= HEAD_ASSIST_YAW or
                                abs_pitch >= HEAD_ASSIST_PITCH)
            if head_contributes:
                return self._result(cheating=True, reason=gaze_direction,
                                    face_count=face_count, yaw=yaw, pitch=pitch,
                                    gaze=gaze_direction)
            # else: eye shift alone → not flagged, pass through as "center"

        # 5. Phone
        logger.info(" [AI Step] Running phone detector (YOLOv8)...")
        phone_found, _ = self.phone_detector.detect(frame)

        if phone_found:
            return self._result(cheating=True, reason="phone_detected",
                                face_count=face_count, yaw=yaw, pitch=pitch,
                                gaze=gaze_direction or "center", phone=True)

        # All clear
        return self._result(cheating=False, reason=None,
                            face_count=face_count, yaw=yaw, pitch=pitch,
                            gaze=gaze_direction or "center", phone=False)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _result(
        cheating: bool,
        reason: Optional[str],
        face_count: int = 0,
        yaw: Optional[float] = None,
        pitch: Optional[float] = None,
        gaze: Optional[str] = None,
        phone: bool = False,
    ) -> Dict[str, Any]:
        head_pose = {"yaw": yaw, "pitch": pitch} if yaw is not None else None
        return {
            "cheating": cheating,
            "reason":   reason,
            "details": {
                "face_count":     face_count,
                "head_pose":      head_pose,
                "gaze_direction": gaze,
                "phone_detected": phone,
            },
        }

    def close(self):
        """Release all MediaPipe resources."""
        self.face_detector.close()
        self.face_mesh.close()
        self.head_pose.close()
        self.eye_gaze.close()
