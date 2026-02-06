"""YOLO model wrapper for defect detection."""

from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np

from src.models import BoundingBox, DefectDetection, DefectType
from src.utils.constants import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MODEL_PATH,
    ErrorCode,
    ERROR_MESSAGES,
)


class YOLODetector:
    """Wrapper for YOLO model inference."""

    # Class name mapping from model to DefectType
    CLASS_MAPPING = {
        "thread": DefectType.THREAD,
        "needle": DefectType.NEEDLE,
    }

    def __init__(self):
        """Initialize the detector."""
        self._model = None
        self._model_path: str = ""
        self._is_loaded: bool = False
        self._device: str = ""

    def load_model(self, model_path: str = DEFAULT_MODEL_PATH) -> bool:
        """Load the YOLO model.

        Args:
            model_path: Path to the model file (best.pt).

        Returns:
            True if loading successful, False otherwise.

        Raises:
            FileNotFoundError: If model file doesn't exist.
            RuntimeError: If model loading fails.
        """
        path = Path(model_path)

        if not path.exists():
            raise FileNotFoundError(
                f"{ERROR_MESSAGES[ErrorCode.MODEL_NOT_FOUND]}: {model_path}"
            )

        try:
            from ultralytics import YOLO

            self._model = YOLO(str(path))
            self._model_path = str(path)

            # Check if CUDA is available
            import torch
            if torch.cuda.is_available():
                self._device = "cuda"
                print(f"Using GPU: {torch.cuda.get_device_name(0)}")
            else:
                self._device = "cpu"
                print("Warning: CUDA not available, using CPU")

            self._is_loaded = True
            return True

        except Exception as e:
            self._is_loaded = False
            raise RuntimeError(
                f"{ERROR_MESSAGES[ErrorCode.MODEL_LOAD_FAILED]}: {e}"
            )

    def detect(
        self,
        frame: np.ndarray,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    ) -> List[DefectDetection]:
        """Detect defects in a frame.

        Args:
            frame: BGR format image (numpy array, shape: H x W x 3).
            confidence_threshold: Minimum confidence for detection (0.0 to 1.0).

        Returns:
            List of DefectDetection objects for detected defects.
        """
        if not self._is_loaded or self._model is None:
            return []

        try:
            # Run inference
            # iou: NMS IoU threshold - lower value merges more overlapping boxes
            results = self._model(
                frame,
                conf=confidence_threshold,
                iou=0.4,  # Default 0.7, lower = fewer duplicate detections
                device=self._device,
                verbose=False
            )

            detections = []
            timestamp = datetime.now()

            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue

                for i in range(len(boxes)):
                    # Get box coordinates (xyxy format)
                    xyxy = boxes.xyxy[i].cpu().numpy()
                    x1, y1, x2, y2 = map(int, xyxy)

                    # Get confidence
                    conf = float(boxes.conf[i].cpu().numpy())

                    # Get class
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    cls_name = self._model.names.get(cls_id, "unknown")

                    # Map to DefectType
                    defect_type = self.CLASS_MAPPING.get(cls_name.lower())
                    if defect_type is None:
                        continue  # Skip unknown classes

                    # Create detection
                    bbox = BoundingBox(
                        x=x1,
                        y=y1,
                        width=x2 - x1,
                        height=y2 - y1
                    )

                    detection = DefectDetection(
                        defect_type=defect_type,
                        confidence=conf,
                        bbox=bbox,
                        timestamp=timestamp
                    )

                    detections.append(detection)

            return detections

        except Exception as e:
            print(f"Detection error: {e}")
            return []

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._is_loaded

    def get_model_path(self) -> str:
        """Get the loaded model path."""
        return self._model_path

    def get_device(self) -> str:
        """Get the device being used for inference."""
        return self._device

    def get_class_names(self) -> List[str]:
        """Get the class names from the model."""
        if self._model is None:
            return []
        return list(self._model.names.values())

    def unload(self) -> None:
        """Unload the model to free resources."""
        self._model = None
        self._is_loaded = False
        self._model_path = ""
