"""Pytest fixtures for Real-time Defect Detection System tests."""

import os
os.environ.setdefault("QT_API", "pyside6")

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock
from datetime import datetime

from src.models import (
    DefectType,
    BoundingBox,
    DefectDetection,
    MonitoringSession,
    AppConfig,
)


@pytest.fixture
def sample_config():
    """Create a sample AppConfig for testing."""
    return AppConfig(
        camera_source="0",
        confidence_threshold=0.5,
        model_path="best.pt",
        alert_sound_enabled=True,
        alert_sound_path="assets/sounds/alert.wav",
    )


@pytest.fixture
def sample_bbox():
    """Create a sample BoundingBox for testing."""
    return BoundingBox(x=100, y=100, width=50, height=50)


@pytest.fixture
def sample_detection(sample_bbox):
    """Create a sample DefectDetection for testing."""
    return DefectDetection(
        defect_type=DefectType.THREAD,
        confidence=0.85,
        bbox=sample_bbox,
        timestamp=datetime.now(),
    )


@pytest.fixture
def sample_frame():
    """Create a sample video frame (720p BGR image)."""
    return np.zeros((720, 1280, 3), dtype=np.uint8)


@pytest.fixture
def mock_camera():
    """Create a mock CameraService."""
    camera = Mock()
    camera.connect.return_value = True
    camera.disconnect.return_value = None
    camera.is_connected.return_value = True
    camera.get_resolution.return_value = (1280, 720)
    camera.set_resolution.return_value = True

    # Create a sample frame for read_frame
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    camera.read_frame.return_value = (True, frame)

    return camera


@pytest.fixture
def mock_detector():
    """Create a mock YOLODetector."""
    detector = Mock()
    detector.load_model.return_value = True
    detector.is_loaded.return_value = True
    detector.get_device.return_value = "cuda"
    detector.get_class_names.return_value = ["thread", "needle"]

    # Return empty detections by default
    detector.detect.return_value = []

    return detector


@pytest.fixture
def mock_detector_with_detection(sample_detection):
    """Create a mock YOLODetector that returns a detection."""
    detector = Mock()
    detector.load_model.return_value = True
    detector.is_loaded.return_value = True
    detector.get_device.return_value = "cuda"
    detector.get_class_names.return_value = ["thread", "needle"]
    detector.detect.return_value = [sample_detection]

    return detector


@pytest.fixture
def monitoring_session():
    """Create a MonitoringSession for testing."""
    session = MonitoringSession()
    return session


@pytest.fixture
def active_session():
    """Create an active MonitoringSession for testing."""
    session = MonitoringSession()
    session.start()
    return session
