"""
Head pose estimator using MediaPipe Face Mesh.
Estimates yaw (left/right) and pitch (up/down) using solvePnP.
"""
import cv2
import numpy as np
from typing import Optional, Tuple

# 3D reference face model points (generic human face)
MODEL_POINTS_3D = np.array([
    (0.0,    0.0,    0.0),     # Nose tip          - landmark 1
    (0.0,   -330.0, -65.0),    # Chin              - landmark 152
    (-225.0, 170.0, -135.0),   # Left eye corner   - landmark 263
    (225.0,  170.0, -135.0),   # Right eye corner  - landmark 33
    (-150.0, -150.0, -125.0),  # Left mouth corner - landmark 287
    (150.0,  -150.0, -125.0),  # Right mouth corner - landmark 57
], dtype=np.float64)

# Corresponding MediaPipe landmark indices
LANDMARK_IDS = [1, 152, 263, 33, 287, 57]

YAW_THRESHOLD   = 20.0   # degrees - looking left/right
PITCH_THRESHOLD = 15.0   # degrees - looking up/down


class HeadPoseEstimator:
    def estimate_from_landmarks(
        self, landmarks, w: int, h: int
    ) -> Tuple[Optional[float], Optional[float], Optional[str]]:
        """
        Estimate head pose directly from FaceMesh landmarks.
        Avoids redundant FaceMesh processing.
        """
        if not landmarks:
            return None, None, None

        # 2D image points for selected landmarks
        image_points = np.array([
            (landmarks[idx].x * w, landmarks[idx].y * h)
            for idx in LANDMARK_IDS
        ], dtype=np.float64)

        # Camera intrinsics (estimated)
        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array([
            [focal_length, 0,            center[0]],
            [0,            focal_length, center[1]],
            [0,            0,            1         ],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))

        success, rotation_vec, _ = cv2.solvePnP(
            MODEL_POINTS_3D,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return None, None, None

        rotation_mat, _ = cv2.Rodrigues(rotation_vec)
        pose_mat = cv2.hconcat([rotation_mat, np.zeros((3, 1))])
        _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(pose_mat)

        pitch = float(euler[0][0])
        yaw   = float(euler[1][0])

        direction = "center"
        if abs(yaw)   > YAW_THRESHOLD:
            direction = "looking_left_head" if yaw < 0 else "looking_right_head"
        elif abs(pitch) > PITCH_THRESHOLD:
            direction = "looking_up_head"   if pitch < 0 else "looking_down_head"

        return round(yaw, 2), round(pitch, 2), direction

    def close(self):
        pass # No longer owns a FaceMesh instance
