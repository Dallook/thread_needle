"""Unit tests for CameraService."""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock

from src.services.camera import CameraService


class TestCameraService:
    """Tests for CameraService class."""

    def test_init(self):
        """Test camera service initialization."""
        camera = CameraService()

        assert camera._capture is None
        assert camera._source == ""
        assert camera._is_connected is False

    def test_is_connected_initially_false(self):
        """Test that is_connected returns False initially."""
        camera = CameraService()
        assert camera.is_connected() is False

    def test_get_resolution_default(self):
        """Test default resolution."""
        camera = CameraService()
        resolution = camera.get_resolution()

        assert resolution == (1280, 720)

    def test_get_source_empty_initially(self):
        """Test that source is empty initially."""
        camera = CameraService()
        assert camera.get_source() == ""

    def test_disconnect_when_not_connected(self):
        """Test disconnect when not connected does nothing."""
        camera = CameraService()
        camera.disconnect()  # Should not raise

        assert camera.is_connected() is False

    def test_read_frame_when_not_connected(self):
        """Test read_frame returns failure when not connected."""
        camera = CameraService()
        success, frame = camera.read_frame()

        assert success is False
        assert frame is None

    @patch("src.services.camera.cv2.VideoCapture")
    def test_connect_usb_camera_success(self, mock_cv2_capture):
        """Test successful USB camera connection."""
        # Setup mock
        mock_capture = MagicMock()
        mock_capture.isOpened.return_value = True
        mock_capture.read.return_value = (True, np.zeros((720, 1280, 3), dtype=np.uint8))
        mock_cv2_capture.return_value = mock_capture

        camera = CameraService()
        result = camera.connect("0")

        assert result is True
        assert camera.is_connected() is True
        assert camera.get_source() == "0"

    @patch("src.services.camera.cv2.VideoCapture")
    def test_connect_usb_camera_failure(self, mock_cv2_capture):
        """Test failed USB camera connection."""
        mock_capture = MagicMock()
        mock_capture.isOpened.return_value = False
        mock_cv2_capture.return_value = mock_capture

        camera = CameraService()
        result = camera.connect("0")

        assert result is False
        assert camera.is_connected() is False

    @patch("src.services.camera.cv2.VideoCapture")
    def test_connect_ip_camera(self, mock_cv2_capture):
        """Test IP camera connection."""
        mock_capture = MagicMock()
        mock_capture.isOpened.return_value = True
        mock_capture.read.return_value = (True, np.zeros((720, 1280, 3), dtype=np.uint8))
        mock_cv2_capture.return_value = mock_capture

        camera = CameraService()
        result = camera.connect("rtsp://192.168.1.100/stream")

        assert result is True
        mock_cv2_capture.assert_called_once_with("rtsp://192.168.1.100/stream")

    @patch("src.services.camera.cv2.VideoCapture")
    def test_read_frame_success(self, mock_cv2_capture):
        """Test successful frame read."""
        test_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        mock_capture = MagicMock()
        mock_capture.isOpened.return_value = True
        mock_capture.read.return_value = (True, test_frame)
        mock_cv2_capture.return_value = mock_capture

        camera = CameraService()
        camera.connect("0")
        success, frame = camera.read_frame()

        assert success is True
        assert frame is not None
        assert frame.shape == (720, 1280, 3)

    @patch("src.services.camera.cv2.VideoCapture")
    def test_disconnect(self, mock_cv2_capture):
        """Test camera disconnect."""
        mock_capture = MagicMock()
        mock_capture.isOpened.return_value = True
        mock_capture.read.return_value = (True, np.zeros((720, 1280, 3), dtype=np.uint8))
        mock_cv2_capture.return_value = mock_capture

        camera = CameraService()
        camera.connect("0")
        camera.disconnect()

        assert camera.is_connected() is False
        assert camera.get_source() == ""
        mock_capture.release.assert_called_once()

    def test_set_resolution(self):
        """Test setting resolution when not connected."""
        camera = CameraService()
        result = camera.set_resolution(1920, 1080)

        assert result is True
        assert camera._resolution == (1920, 1080)

    @patch("src.services.camera.cv2.VideoCapture")
    def test_get_fps(self, mock_cv2_capture):
        """Test getting FPS."""
        mock_capture = MagicMock()
        mock_capture.isOpened.return_value = True
        mock_capture.read.return_value = (True, np.zeros((720, 1280, 3), dtype=np.uint8))
        mock_capture.get.return_value = 30.0
        mock_cv2_capture.return_value = mock_capture

        camera = CameraService()
        camera.connect("0")
        fps = camera.get_fps()

        assert fps == 30.0

    def test_get_fps_not_connected(self):
        """Test getting FPS when not connected returns 0."""
        camera = CameraService()
        fps = camera.get_fps()

        assert fps == 0.0
