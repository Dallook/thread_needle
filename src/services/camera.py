"""Camera capture service supporting USB and IP cameras."""

import os
from typing import Optional, Tuple
import cv2
import numpy as np

from src.utils.constants import DEFAULT_RESOLUTION, ErrorCode, ERROR_MESSAGES


class CameraService:
    """Service for capturing video frames from USB or IP cameras."""

    def __init__(self):
        """Initialize the camera service."""
        self._capture: Optional[cv2.VideoCapture] = None
        self._source: str = ""
        self._resolution: Tuple[int, int] = DEFAULT_RESOLUTION
        self._is_connected: bool = False

    def connect(self, source: str) -> bool:
        """Connect to a camera source.

        Args:
            source: Camera source - USB index ("0", "1", ...) or RTSP URL.

        Returns:
            True if connection successful, False otherwise.
        """
        # Disconnect existing connection
        if self._capture is not None:
            self.disconnect()

        # Determine source type and create capture
        try:
            if source.startswith("rtsp://") or source.startswith("http://"):
                # IP camera (RTSP stream) - Use FFMPEG with optimized settings
                # Set FFMPEG options for lower latency
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"

                self._capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG)

                if self._capture.isOpened():
                    # Buffer size: 1=lowest latency, 3=more stable
                    self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 3)
                    # Set shorter timeout
                    self._capture.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
                    self._capture.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
            else:
                # USB camera (index)
                camera_index = int(source)
                self._capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

            if not self._capture.isOpened():
                self._is_connected = False
                return False

            # Set resolution
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._resolution[0])
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._resolution[1])

            # Verify connection with a test read
            ret, _ = self._capture.read()
            if not ret:
                self._is_connected = False
                return False

            self._source = source
            self._is_connected = True
            return True

        except (ValueError, cv2.error) as e:
            print(f"Camera connection error: {e}")
            self._is_connected = False
            return False

    def disconnect(self) -> None:
        """Disconnect from the camera."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._is_connected = False
        self._source = ""

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a frame from the camera.

        Returns:
            Tuple of (success, frame). Frame is BGR format numpy array or None.
        """
        if self._capture is None or not self._is_connected:
            return False, None

        try:
            # For RTSP streams, grab multiple frames to get the latest one
            # This helps reduce buffer lag
            if self._source.startswith("rtsp://") or self._source.startswith("http://"):
                # Grab frames to clear buffer (don't decode)
                for _ in range(2):
                    self._capture.grab()

            ret, frame = self._capture.read()
            if not ret:
                self._is_connected = False
                return False, None
            return True, frame
        except cv2.error as e:
            print(f"Frame read error: {e}")
            self._is_connected = False
            return False, None

    def is_connected(self) -> bool:
        """Check if camera is connected.

        Returns:
            True if connected, False otherwise.
        """
        return self._is_connected

    def get_resolution(self) -> Tuple[int, int]:
        """Get current resolution.

        Returns:
            Tuple of (width, height).
        """
        if self._capture is not None and self._is_connected:
            width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return (width, height)
        return self._resolution

    def set_resolution(self, width: int, height: int) -> bool:
        """Set camera resolution.

        Args:
            width: Frame width in pixels.
            height: Frame height in pixels.

        Returns:
            True if resolution set successfully, False otherwise.
        """
        self._resolution = (width, height)

        if self._capture is not None and self._is_connected:
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

            # Verify resolution was set
            actual_width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

            if actual_width != width or actual_height != height:
                print(f"Warning: Requested {width}x{height}, got {actual_width}x{actual_height}")
                self._resolution = (actual_width, actual_height)
                return False

        return True

    def get_fps(self) -> float:
        """Get camera FPS.

        Returns:
            Frames per second.
        """
        if self._capture is not None and self._is_connected:
            return self._capture.get(cv2.CAP_PROP_FPS)
        return 0.0

    def get_source(self) -> str:
        """Get current camera source.

        Returns:
            Camera source string.
        """
        return self._source

    @staticmethod
    def list_available_cameras(max_index: int = 3) -> list[int]:
        """List available USB camera indices.

        Args:
            max_index: Maximum index to check.

        Returns:
            List of available camera indices.
        """
        available = []
        for i in range(max_index):
            try:
                # Try without DSHOW first (less warnings)
                cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    ret, _ = cap.read()
                    if ret:
                        available.append(i)
                    cap.release()
            except Exception:
                pass
        return available
