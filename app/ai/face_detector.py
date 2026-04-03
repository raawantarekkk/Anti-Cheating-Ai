"""
Face detector using MediaPipe Face Detection.
Detects how many faces are visible in a frame.
"""
import cv2
import numpy as np
from typing import List, Tuple

from mediapipe.python.solutions import face_detection as mp_face_detection


class FaceDetector:
    def __init__(self, min_detection_confidence: float = 0.5):
        self.mp_face_detection = mp_face_detection
        self.detector = mp_face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=min_detection_confidence,
        )

    def detect(self, frame: np.ndarray) -> Tuple[int, List]:
        """
        Detect faces in a BGR numpy frame.

        Returns:
            (face_count, detections_list)
        """
        # MediaPipe requires RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb_frame)

        if not results.detections:
            return 0, []

        return len(results.detections), results.detections

    def close(self):
        self.detector.close()
