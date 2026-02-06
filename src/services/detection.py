"""Detection pipeline service for real-time defect detection."""

from typing import List, Optional, Callable, Dict
from collections import deque
from dataclasses import dataclass, field
import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal, QObject

from src.models import DefectDetection, MonitoringSession, DefectType, BoundingBox
from src.models.detector import YOLODetector
from src.services.camera import CameraService
from src.utils.constants import DEFAULT_CONFIDENCE_THRESHOLD, TARGET_FPS

# Maximum height for inference (frames larger than this will be resized)
# 2160 = 4K (no resize), 1440 = 1440p, 1080 = 1080p
MAX_INFERENCE_HEIGHT = 2160  # Use original 4K for better accuracy

# Temporal voting settings
VOTING_HISTORY_SIZE = 7  # Number of frames to track
VOTING_IOU_THRESHOLD = 0.3  # IoU threshold to consider same object
VOTING_MIN_VOTES = 3  # Minimum votes required to confirm detection


@dataclass
class TrackedDetection:
    """A detection tracked across multiple frames."""
    bbox: BoundingBox
    class_votes: Dict[DefectType, int] = field(default_factory=dict)
    confidence_sum: float = 0.0
    vote_count: int = 0
    last_seen: float = 0.0

    def add_vote(self, defect_type: DefectType, confidence: float) -> None:
        """Add a vote for a defect type."""
        self.class_votes[defect_type] = self.class_votes.get(defect_type, 0) + 1
        self.confidence_sum += confidence
        self.vote_count += 1
        self.last_seen = time.time()

    def get_voted_type(self) -> Optional[DefectType]:
        """Get the defect type with most votes."""
        if not self.class_votes:
            return None
        return max(self.class_votes, key=self.class_votes.get)

    def get_average_confidence(self) -> float:
        """Get average confidence across votes."""
        if self.vote_count == 0:
            return 0.0
        return self.confidence_sum / self.vote_count


class DetectionTracker:
    """Tracks detections across frames for temporal voting."""

    def __init__(self, iou_threshold: float = VOTING_IOU_THRESHOLD,
                 max_age: float = 0.5):
        self.tracked: List[TrackedDetection] = []
        self.iou_threshold = iou_threshold
        self.max_age = max_age  # Max seconds without detection before removal

    def _calculate_iou(self, box1: BoundingBox, box2: BoundingBox) -> float:
        """Calculate IoU between two bounding boxes."""
        x1_1, y1_1, x2_1, y2_1 = box1.to_xyxy()
        x1_2, y1_2, x2_2, y2_2 = box2.to_xyxy()

        # Intersection
        xi1 = max(x1_1, x1_2)
        yi1 = max(y1_1, y1_2)
        xi2 = min(x2_1, x2_2)
        yi2 = min(y2_1, y2_2)

        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0

        inter_area = (xi2 - xi1) * (yi2 - yi1)

        # Union
        box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = box1_area + box2_area - inter_area

        if union_area == 0:
            return 0.0

        return inter_area / union_area

    def update(self, detections: List[DefectDetection]) -> List[DefectDetection]:
        """Update tracker with new detections and return voted results."""
        current_time = time.time()

        # Remove old tracked detections
        self.tracked = [t for t in self.tracked
                       if current_time - t.last_seen < self.max_age]

        # Match new detections to existing tracked objects
        used_tracked = set()

        for detection in detections:
            best_iou = 0.0
            best_idx = -1

            for idx, tracked in enumerate(self.tracked):
                if idx in used_tracked:
                    continue
                iou = self._calculate_iou(detection.bbox, tracked.bbox)
                if iou > best_iou and iou >= self.iou_threshold:
                    best_iou = iou
                    best_idx = idx

            if best_idx >= 0:
                # Update existing tracked detection
                self.tracked[best_idx].add_vote(detection.defect_type, detection.confidence)
                # Update bbox position (use latest)
                self.tracked[best_idx].bbox = detection.bbox
                used_tracked.add(best_idx)
            else:
                # Create new tracked detection
                new_tracked = TrackedDetection(bbox=detection.bbox)
                new_tracked.add_vote(detection.defect_type, detection.confidence)
                self.tracked.append(new_tracked)

        # Generate voted results
        from datetime import datetime
        voted_detections = []
        current_timestamp = datetime.now()

        for tracked in self.tracked:
            if tracked.vote_count >= VOTING_MIN_VOTES:
                voted_type = tracked.get_voted_type()
                if voted_type:
                    voted_detection = DefectDetection(
                        defect_type=voted_type,
                        confidence=tracked.get_average_confidence(),
                        bbox=tracked.bbox,
                        timestamp=current_timestamp
                    )
                    voted_detections.append(voted_detection)

        return voted_detections


class DetectionSignals(QObject):
    """Signals emitted by the detection pipeline."""

    # Frame ready with overlays drawn
    frame_ready = Signal(np.ndarray)

    # Defects detected in current frame
    detection_found = Signal(list)  # List[DefectDetection]

    # Statistics updated
    stats_updated = Signal(object)  # MonitoringSession

    # Camera status changed
    camera_status_changed = Signal(bool, str)  # (connected, message)

    # Error occurred
    error_occurred = Signal(str)


class DetectionWorker(QThread):
    """Worker thread for camera capture and detection."""

    def __init__(
        self,
        camera: CameraService,
        detector: YOLODetector,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    ):
        super().__init__()
        self.camera = camera
        self.detector = detector
        self.confidence_threshold = confidence_threshold
        self.signals = DetectionSignals()

        self._running = False
        self._session = MonitoringSession()

        # Temporal voting tracker
        self._tracker = DetectionTracker()

        # Callback for alerts (set by AlertService)
        self._alert_callback: Optional[Callable[[DefectDetection], None]] = None

        # Callback for statistics (set by StatisticsService)
        self._stats_callback: Optional[Callable[[DefectDetection], None]] = None

    def set_alert_callback(self, callback: Callable[[DefectDetection], None]) -> None:
        """Set callback for when defect is detected."""
        self._alert_callback = callback

    def set_stats_callback(self, callback: Callable[[DefectDetection], None]) -> None:
        """Set callback for statistics recording."""
        self._stats_callback = callback

    def run(self) -> None:
        """Main detection loop."""
        self._running = True
        self._session.start()
        self.signals.stats_updated.emit(self._session)

        frame_interval = 1.0 / TARGET_FPS
        last_frame_time = 0

        while self._running:
            current_time = time.time()

            # Rate limiting
            if current_time - last_frame_time < frame_interval:
                time.sleep(0.001)
                continue

            # Read frame
            success, frame = self.camera.read_frame()

            if not success:
                if not self.camera.is_connected():
                    self.signals.camera_status_changed.emit(False, "카메라 연결이 끊어졌습니다")
                    self._running = False
                continue

            last_frame_time = current_time

            # Resize frame for inference if too large (4K -> 1080p)
            original_frame = frame
            scale_factor = 1.0
            if frame.shape[0] > MAX_INFERENCE_HEIGHT:
                scale_factor = MAX_INFERENCE_HEIGHT / frame.shape[0]
                inference_frame = cv2.resize(
                    frame, None, fx=scale_factor, fy=scale_factor,
                    interpolation=cv2.INTER_LINEAR
                )
            else:
                inference_frame = frame

            # Run detection on resized frame
            detections = self.detector.detect(inference_frame, self.confidence_threshold)

            # Scale bounding boxes back to original resolution
            if scale_factor != 1.0:
                for detection in detections:
                    detection.bbox.x = int(detection.bbox.x / scale_factor)
                    detection.bbox.y = int(detection.bbox.y / scale_factor)
                    detection.bbox.width = int(detection.bbox.width / scale_factor)
                    detection.bbox.height = int(detection.bbox.height / scale_factor)

            # Apply temporal voting to stabilize classifications
            voted_detections = self._tracker.update(detections)

            # Update session statistics
            self._session.record_frame()
            for detection in voted_detections:
                self._session.record_detection(detection.defect_type)

                # Call alert callback
                if self._alert_callback:
                    self._alert_callback(detection)

                # Call stats callback
                if self._stats_callback:
                    self._stats_callback(detection)

            # Draw overlays on original frame (4K if applicable)
            # Show voted detections (stable classifications)
            frame_with_overlay = self._draw_overlays(original_frame, voted_detections)

            # Emit signals
            self.signals.frame_ready.emit(frame_with_overlay)

            if voted_detections:
                self.signals.detection_found.emit(voted_detections)

            self.signals.stats_updated.emit(self._session)

        # Session ended
        self._session.stop()
        self.signals.stats_updated.emit(self._session)

    def _draw_overlays(
        self,
        frame: np.ndarray,
        detections: List[DefectDetection]
    ) -> np.ndarray:
        """Draw bounding boxes and labels on frame."""
        from src.utils.constants import (
            BBOX_COLOR_THREAD,
            BBOX_COLOR_NEEDLE,
            BBOX_THICKNESS,
            FONT_SCALE,
            FONT_THICKNESS,
        )

        frame_copy = frame.copy()

        # Scale overlay sizes for high resolution frames (4K)
        height = frame.shape[0]
        scale_multiplier = height / 720.0  # Base scale on 720p
        bbox_thickness = max(2, int(BBOX_THICKNESS * scale_multiplier))
        font_scale = FONT_SCALE * scale_multiplier
        font_thickness = max(1, int(FONT_THICKNESS * scale_multiplier))

        for detection in detections:
            # Select color based on defect type
            if detection.defect_type == DefectType.THREAD:
                color = BBOX_COLOR_THREAD
            else:
                color = BBOX_COLOR_NEEDLE

            # Draw bounding box
            x1, y1, x2, y2 = detection.bbox.to_xyxy()
            cv2.rectangle(frame_copy, (x1, y1), (x2, y2), color, bbox_thickness)

            # Draw label with confidence
            label = f"{detection.defect_type.value}: {detection.confidence:.2f}"

            # Calculate label position
            (label_width, label_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
            )

            # Draw label background
            label_padding = int(5 * scale_multiplier)
            cv2.rectangle(
                frame_copy,
                (x1, y1 - label_height - baseline - label_padding),
                (x1 + label_width, y1),
                color,
                -1  # Filled
            )

            # Draw label text
            cv2.putText(
                frame_copy,
                label,
                (x1, y1 - baseline - int(2 * scale_multiplier)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),  # White text
                font_thickness
            )

        return frame_copy

    def stop(self) -> None:
        """Stop the detection loop."""
        self._running = False

    def is_running(self) -> bool:
        """Check if detection loop is running."""
        return self._running

    def get_session(self) -> MonitoringSession:
        """Get current monitoring session."""
        return self._session

    def set_confidence_threshold(self, threshold: float) -> None:
        """Set confidence threshold for detection."""
        self.confidence_threshold = threshold


class DetectionPipeline:
    """Main detection pipeline coordinating camera and detector."""

    def __init__(self):
        self.camera = CameraService()
        self.detector = YOLODetector()
        self._worker: Optional[DetectionWorker] = None
        self._confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD

    def initialize(self, model_path: str, camera_source: str) -> bool:
        """Initialize the pipeline with model and camera.

        Args:
            model_path: Path to YOLO model file.
            camera_source: Camera source string.

        Returns:
            True if initialization successful.
        """
        # Load model
        try:
            self.detector.load_model(model_path)
        except (FileNotFoundError, RuntimeError) as e:
            raise e

        # Connect camera
        if not self.camera.connect(camera_source):
            raise RuntimeError("카메라 연결 실패")

        return True

    def start(self) -> DetectionWorker:
        """Start the detection pipeline.

        Returns:
            DetectionWorker instance with signals.
        """
        if self._worker is not None and self._worker.isRunning():
            return self._worker

        self._worker = DetectionWorker(
            self.camera,
            self.detector,
            self._confidence_threshold
        )
        self._worker.start()
        return self._worker

    def stop(self) -> None:
        """Stop the detection pipeline."""
        if self._worker is not None:
            self._worker.stop()
            self._worker.wait()
            self._worker = None

    def cleanup(self) -> None:
        """Clean up resources."""
        self.stop()
        self.camera.disconnect()
        self.detector.unload()

    def is_running(self) -> bool:
        """Check if pipeline is running."""
        return self._worker is not None and self._worker.isRunning()

    def set_confidence_threshold(self, threshold: float) -> None:
        """Set confidence threshold."""
        self._confidence_threshold = threshold
        if self._worker is not None:
            self._worker.set_confidence_threshold(threshold)

    def get_worker(self) -> Optional[DetectionWorker]:
        """Get current worker instance."""
        return self._worker
