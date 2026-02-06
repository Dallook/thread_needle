"""Video display widget for showing camera feed with detection overlays."""

from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QWidget, QLabel, QVBoxLayout, QSizePolicy


class VideoWidget(QWidget):
    """Widget for displaying video frames with detection overlays."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._setup_ui()
        self._current_frame: Optional[np.ndarray] = None

    def _setup_ui(self) -> None:
        """Set up the widget UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Video display label
        self._video_label = QLabel()
        self._video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video_label.setStyleSheet("background-color: #1a1a1a;")
        self._video_label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )
        self._video_label.setMinimumSize(640, 480)

        # Placeholder text
        self._video_label.setText("카메라 연결 대기 중...")
        self._video_label.setStyleSheet(
            "background-color: #1a1a1a; color: #666666; font-size: 18px;"
        )

        layout.addWidget(self._video_label)

    def update_frame(self, frame: np.ndarray) -> None:
        """Update the displayed frame.

        Args:
            frame: BGR format numpy array from OpenCV.
        """
        self._current_frame = frame

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Get frame dimensions
        height, width, channels = rgb_frame.shape
        bytes_per_line = channels * width

        # Create QImage
        q_image = QImage(
            rgb_frame.data,
            width,
            height,
            bytes_per_line,
            QImage.Format.Format_RGB888
        )

        # Scale to fit widget while maintaining aspect ratio
        scaled_pixmap = QPixmap.fromImage(q_image).scaled(
            self._video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

        self._video_label.setPixmap(scaled_pixmap)

    def show_message(self, message: str, is_error: bool = False) -> None:
        """Show a text message instead of video.

        Args:
            message: Message to display.
            is_error: If True, show in error style (red).
        """
        self._video_label.clear()

        if is_error:
            self._video_label.setStyleSheet(
                "background-color: #1a1a1a; color: #ff4444; font-size: 18px;"
            )
        else:
            self._video_label.setStyleSheet(
                "background-color: #1a1a1a; color: #666666; font-size: 18px;"
            )

        self._video_label.setText(message)

    def clear(self) -> None:
        """Clear the video display."""
        self._video_label.clear()
        self._current_frame = None
        self.show_message("카메라 연결 대기 중...")

    def get_current_frame(self) -> Optional[np.ndarray]:
        """Get the current displayed frame.

        Returns:
            Current frame or None if no frame is displayed.
        """
        return self._current_frame

    def sizeHint(self) -> QSize:
        """Recommended size for the widget."""
        return QSize(1280, 720)
