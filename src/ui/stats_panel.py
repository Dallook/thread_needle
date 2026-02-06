"""Statistics display panel widget."""

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QLabel,
    QFrame,
    QGridLayout,
)

from src.models import MonitoringSession


class StatsPanel(QWidget):
    """Widget for displaying detection statistics."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self) -> None:
        """Set up the widget UI."""
        self.setMinimumWidth(250)
        self.setMaximumWidth(300)
        self.setStyleSheet("background-color: #f5f5f5; border-radius: 5px;")

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # Title
        title = QLabel("Detection Statistics")
        title.setStyleSheet("font-size: 16px; font-weight: bold; padding: 10px;")
        layout.addWidget(title)

        # Stats grid
        stats_frame = QFrame()
        stats_frame.setStyleSheet("background-color: white; border-radius: 3px; padding: 5px;")
        stats_grid = QGridLayout(stats_frame)
        stats_grid.setSpacing(8)

        # Total defects
        self.total_label = QLabel("Total Defects")
        self.total_label.setStyleSheet("font-size: 12px; color: #666;")
        self.total_value = QLabel("0")
        self.total_value.setStyleSheet("font-size: 24px; font-weight: bold; color: #333;")
        self.total_value.setAlignment(Qt.AlignmentFlag.AlignRight)
        stats_grid.addWidget(self.total_label, 0, 0)
        stats_grid.addWidget(self.total_value, 0, 1)

        # Separator
        sep1 = QFrame()
        sep1.setFrameShape(QFrame.Shape.HLine)
        sep1.setStyleSheet("background-color: #ddd;")
        stats_grid.addWidget(sep1, 1, 0, 1, 2)

        # Thread count
        self.thread_label = QLabel("Thread")
        self.thread_label.setStyleSheet("font-size: 12px; color: #cc0000;")
        self.thread_value = QLabel("0")
        self.thread_value.setStyleSheet("font-size: 18px; font-weight: bold; color: #cc0000;")
        self.thread_value.setAlignment(Qt.AlignmentFlag.AlignRight)
        stats_grid.addWidget(self.thread_label, 2, 0)
        stats_grid.addWidget(self.thread_value, 2, 1)

        # Needle count
        self.needle_label = QLabel("Needle")
        self.needle_label.setStyleSheet("font-size: 12px; color: #ff6600;")
        self.needle_value = QLabel("0")
        self.needle_value.setStyleSheet("font-size: 18px; font-weight: bold; color: #ff6600;")
        self.needle_value.setAlignment(Qt.AlignmentFlag.AlignRight)
        stats_grid.addWidget(self.needle_label, 3, 0)
        stats_grid.addWidget(self.needle_value, 3, 1)

        # Separator
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.Shape.HLine)
        sep2.setStyleSheet("background-color: #ddd;")
        stats_grid.addWidget(sep2, 4, 0, 1, 2)

        # Frames processed
        self.frames_label = QLabel("Frames")
        self.frames_label.setStyleSheet("font-size: 12px; color: #666;")
        self.frames_value = QLabel("0")
        self.frames_value.setStyleSheet("font-size: 14px; color: #333;")
        self.frames_value.setAlignment(Qt.AlignmentFlag.AlignRight)
        stats_grid.addWidget(self.frames_label, 5, 0)
        stats_grid.addWidget(self.frames_value, 5, 1)

        # Duration
        self.duration_label = QLabel("Duration")
        self.duration_label.setStyleSheet("font-size: 12px; color: #666;")
        self.duration_value = QLabel("00:00:00")
        self.duration_value.setStyleSheet("font-size: 14px; color: #333;")
        self.duration_value.setAlignment(Qt.AlignmentFlag.AlignRight)
        stats_grid.addWidget(self.duration_label, 6, 0)
        stats_grid.addWidget(self.duration_value, 6, 1)

        # FPS
        self.fps_label = QLabel("FPS")
        self.fps_label.setStyleSheet("font-size: 12px; color: #666;")
        self.fps_value = QLabel("0.0")
        self.fps_value.setStyleSheet("font-size: 14px; color: #333;")
        self.fps_value.setAlignment(Qt.AlignmentFlag.AlignRight)
        stats_grid.addWidget(self.fps_label, 7, 0)
        stats_grid.addWidget(self.fps_value, 7, 1)

        layout.addWidget(stats_frame)

        # Session status
        self.status_label = QLabel("Status: Idle")
        self.status_label.setStyleSheet("font-size: 12px; padding: 5px; color: #666;")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.status_label)

        layout.addStretch()

    def update_stats(self, session: MonitoringSession) -> None:
        """Update displayed statistics from session.

        Args:
            session: MonitoringSession with current statistics.
        """
        self.total_value.setText(str(session.total_defects))
        self.thread_value.setText(str(session.thread_count))
        self.needle_value.setText(str(session.needle_count))
        self.frames_value.setText(str(session.total_frames))

        # Format duration
        duration = int(session.duration_seconds)
        hours = duration // 3600
        minutes = (duration % 3600) // 60
        seconds = duration % 60
        self.duration_value.setText(f"{hours:02d}:{minutes:02d}:{seconds:02d}")

        # Calculate FPS
        if session.duration_seconds > 0:
            fps = session.total_frames / session.duration_seconds
            self.fps_value.setText(f"{fps:.1f}")
        else:
            self.fps_value.setText("0.0")

        # Update status
        if session.is_active:
            self.status_label.setText("Status: Monitoring")
            self.status_label.setStyleSheet("font-size: 12px; padding: 5px; color: #4CAF50;")
        else:
            if session.total_frames > 0:
                self.status_label.setText("Status: Stopped")
                self.status_label.setStyleSheet("font-size: 12px; padding: 5px; color: #f44336;")
            else:
                self.status_label.setText("Status: Idle")
                self.status_label.setStyleSheet("font-size: 12px; padding: 5px; color: #666;")

    def reset(self) -> None:
        """Reset all statistics to default values."""
        self.total_value.setText("0")
        self.thread_value.setText("0")
        self.needle_value.setText("0")
        self.frames_value.setText("0")
        self.duration_value.setText("00:00:00")
        self.fps_value.setText("0.0")
        self.status_label.setText("Status: Idle")
        self.status_label.setStyleSheet("font-size: 12px; padding: 5px; color: #666;")
