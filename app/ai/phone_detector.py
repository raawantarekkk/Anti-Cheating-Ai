"""
Phone / object detector using YOLOv8.
Detects mobile phones (class 67 in COCO) in the frame.
"""
from pathlib import Path
from typing import List, Tuple

import numpy as np

# Lazy import so startup doesn't fail if ultralytics is not yet installed
try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False

PHONE_CLASS_ID   = 67     # COCO class: "cell phone"
CONFIDENCE_THRESHOLD = 0.40
MODEL_PATH = Path(__file__).parent.parent.parent / "models" / "yolov8n.pt"


class PhoneDetector:
    def __init__(self):
        if not _YOLO_AVAILABLE:
            raise ImportError(
                "ultralytics is not installed. Run: pip install ultralytics"
            )
        # If model file doesn't exist locally, ultralytics auto-downloads it.
        model_path = str(MODEL_PATH) if MODEL_PATH.exists() else "yolov8n.pt"
        self.model = YOLO(model_path)

    def detect(self, frame: np.ndarray) -> Tuple[bool, List[dict]]:
        """
        Detect phones in a BGR frame.

        Returns:
            (phone_found: bool, detections: list of dicts with box, confidence)
        """
        # 320 imgsz provides a 2-4x speedup on CPU compared to the default 640.
        # Cell phones are large/distinct enough that 320 is plenty accurate.
        results = self.model(frame, verbose=False, imgsz=320)[0]
        phones  = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            if cls_id == PHONE_CLASS_ID and conf >= CONFIDENCE_THRESHOLD:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                phones.append({
                    "confidence": round(conf, 3),
                    "box": {
                        "x1": int(x1), "y1": int(y1),
                        "x2": int(x2), "y2": int(y2),
                    },
                })

        return len(phones) > 0, phones
