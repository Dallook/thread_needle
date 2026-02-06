"""Main application window."""

from typing import Optional, List

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QMessageBox,
    QStatusBar,
    QCheckBox,
)
from PySide6.QtGui import QCloseEvent

from src.models import DefectDetection, MonitoringSession, AppConfig
from src.services.detection import DetectionPipeline, DetectionWorker
from src.services.alert import AlertService
from src.ui.video_widget import VideoWidget
from src.utils.config import ConfigService
from src.utils.constants import WINDOW_TITLE, WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT


class MainWindow(QMainWindow):
    """Main application window for defect detection."""

    def __init__(
        self,
        pipeline: DetectionPipeline,
        config: AppConfig,
        config_service: Optional[ConfigService] = None,
        parent: Optional[QWidget] = None
    ):
        super().__init__(parent)
        self.pipeline = pipeline
        self.config = config
        self.config_service = config_service or ConfigService()
        self._worker: Optional[DetectionWorker] = None

        # Alert service
        self.alert_service = AlertService()
        self.alert_service.set_sound_enabled(config.alert_sound_enabled)
        self.alert_service.set_sound_path(config.alert_sound_path)

        # Alert state
        self._alert_active = False
        self._alert_timer: Optional[QTimer] = None

        self._setup_ui()
        self._connect_signals()
        self._connect_alert_signals()

    def _setup_ui(self) -> None:
        """Set up the main window UI."""
        self.setWindowTitle(WINDOW_TITLE)
        self.setMinimumSize(WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT)

        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Main layout
        main_layout = QHBoxLayout(central_widget)

        # Left side: Video display
        video_layout = QVBoxLayout()

        self.video_widget = VideoWidget()
        video_layout.addWidget(self.video_widget, stretch=1)

        # Control buttons
        button_layout = QHBoxLayout()

        self.start_button = QPushButton("Start")
        self.start_button.setMinimumHeight(40)
        self.start_button.setStyleSheet(
            "QPushButton { background-color: #4CAF50; color: white; font-size: 14px; font-weight: bold; }"
            "QPushButton:hover { background-color: #45a049; }"
            "QPushButton:disabled { background-color: #cccccc; }"
        )

        self.stop_button = QPushButton("Stop")
        self.stop_button.setMinimumHeight(40)
        self.stop_button.setEnabled(False)
        self.stop_button.setStyleSheet(
            "QPushButton { background-color: #f44336; color: white; font-size: 14px; font-weight: bold; }"
            "QPushButton:hover { background-color: #da190b; }"
            "QPushButton:disabled { background-color: #cccccc; }"
        )

        self.settings_button = QPushButton("Settings")
        self.settings_button.setMinimumHeight(40)
        self.settings_button.setStyleSheet(
            "QPushButton { background-color: #2196F3; color: white; font-size: 14px; font-weight: bold; }"
            "QPushButton:hover { background-color: #1976D2; }"
        )

        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.stop_button)
        button_layout.addWidget(self.settings_button)

        video_layout.addLayout(button_layout)

        main_layout.addLayout(video_layout, stretch=3)

        # Right side: Stats panel (placeholder - will be implemented in US3)
        self.stats_widget = QWidget()
        self.stats_widget.setMinimumWidth(250)
        self.stats_widget.setMaximumWidth(300)
        self.stats_widget.setStyleSheet("background-color: #f5f5f5; border-radius: 5px;")

        stats_layout = QVBoxLayout(self.stats_widget)

        stats_title = QLabel("Detection Statistics")
        stats_title.setStyleSheet("font-size: 16px; font-weight: bold; padding: 10px; color: #222222;")
        stats_layout.addWidget(stats_title)

        self.stats_total_label = QLabel("Total Defects: 0")
        self.stats_total_label.setStyleSheet("font-size: 14px; padding: 5px 10px; color: #333333;")
        stats_layout.addWidget(self.stats_total_label)

        self.stats_thread_label = QLabel("Thread: 0")
        self.stats_thread_label.setStyleSheet("font-size: 14px; padding: 5px 10px; color: #cc0000;")
        stats_layout.addWidget(self.stats_thread_label)

        self.stats_needle_label = QLabel("Needle: 0")
        self.stats_needle_label.setStyleSheet("font-size: 14px; padding: 5px 10px; color: #ff6600;")
        stats_layout.addWidget(self.stats_needle_label)

        self.stats_frames_label = QLabel("Frames: 0")
        self.stats_frames_label.setStyleSheet("font-size: 14px; padding: 5px 10px; color: #333333;")
        stats_layout.addWidget(self.stats_frames_label)

        # Alert indicator
        self.alert_indicator = QLabel("●")
        self.alert_indicator.setStyleSheet("font-size: 24px; color: #cccccc; padding: 10px;")
        self.alert_indicator.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stats_layout.addWidget(self.alert_indicator)

        # Alert dismiss button
        self.dismiss_button = QPushButton("Dismiss Alert")
        self.dismiss_button.setEnabled(False)
        self.dismiss_button.setStyleSheet(
            "QPushButton { background-color: #ff9800; color: white; }"
            "QPushButton:disabled { background-color: #cccccc; }"
        )
        stats_layout.addWidget(self.dismiss_button)

        # Sound toggle
        self.sound_checkbox = QCheckBox("Sound Enabled")
        self.sound_checkbox.setChecked(self.config.alert_sound_enabled)
        self.sound_checkbox.setStyleSheet("padding: 10px; color: #333333;")
        stats_layout.addWidget(self.sound_checkbox)

        stats_layout.addStretch()

        main_layout.addWidget(self.stats_widget)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

    def _connect_signals(self) -> None:
        """Connect button signals to slots."""
        self.start_button.clicked.connect(self._on_start)
        self.stop_button.clicked.connect(self._on_stop)
        self.settings_button.clicked.connect(self._on_settings)
        self.dismiss_button.clicked.connect(self._on_dismiss_alert)
        self.sound_checkbox.stateChanged.connect(self._on_sound_toggle)

    def _connect_alert_signals(self) -> None:
        """Connect alert service signals."""
        self.alert_service.signals.alert_triggered.connect(self._on_alert_triggered)
        self.alert_service.signals.alert_dismissed.connect(self._on_alert_dismissed)

    def _on_sound_toggle(self, state: int) -> None:
        """Handle sound toggle checkbox."""
        enabled = state == Qt.CheckState.Checked.value
        self.alert_service.set_sound_enabled(enabled)
        self.config.alert_sound_enabled = enabled

    def _on_settings(self) -> None:
        """Handle settings button click."""
        from src.ui.settings_dialog import SettingsDialog

        # Stop monitoring before changing settings
        was_running = self.pipeline.is_running()
        if was_running:
            self._on_stop()

        old_camera_source = self.config.camera_source

        dialog = SettingsDialog(self.config, self.config_service, self)
        if dialog.exec():
            # Update config
            self.config = dialog.get_config()

            # Update alert service
            self.alert_service.set_sound_enabled(self.config.alert_sound_enabled)
            self.alert_service.set_sound_path(self.config.alert_sound_path)

            # Update sound checkbox
            self.sound_checkbox.setChecked(self.config.alert_sound_enabled)

            # Update pipeline confidence threshold
            self.pipeline.set_confidence_threshold(self.config.confidence_threshold)

            # Reconnect camera if source changed
            if self.config.camera_source != old_camera_source:
                self.status_bar.showMessage("Connecting to camera...")
                self.pipeline.camera.disconnect()
                if self.pipeline.camera.connect(self.config.camera_source):
                    self.status_bar.showMessage(f"Connected to: {self.config.camera_source}")
                else:
                    self.status_bar.showMessage("Camera connection failed")
                    QMessageBox.warning(
                        self,
                        "Camera Error",
                        f"Failed to connect to camera:\n{self.config.camera_source}"
                    )
            else:
                self.status_bar.showMessage("Settings updated")

    def _on_alert_triggered(self, detection: DefectDetection) -> None:
        """Handle alert triggered by AlertService."""
        self._trigger_alert()

    def _on_alert_dismissed(self) -> None:
        """Handle alert dismissed by AlertService."""
        pass  # Already handled by _on_dismiss_alert

    def _on_start(self) -> None:
        """Handle start button click."""
        try:
            self._worker = self.pipeline.start()

            # Connect worker signals
            self._worker.signals.frame_ready.connect(self._on_frame_ready)
            self._worker.signals.detection_found.connect(self._on_detection_found)
            self._worker.signals.stats_updated.connect(self._on_stats_updated)
            self._worker.signals.camera_status_changed.connect(self._on_camera_status)
            self._worker.signals.error_occurred.connect(self._on_error)

            # Update UI
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            self.status_bar.showMessage("Monitoring started")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to start: {str(e)}")

    def _on_stop(self) -> None:
        """Handle stop button click."""
        self.pipeline.stop()
        self._worker = None

        # Update UI
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.status_bar.showMessage("Monitoring stopped")

    def _on_frame_ready(self, frame: np.ndarray) -> None:
        """Handle new frame from detection pipeline."""
        self.video_widget.update_frame(frame)

    def _on_detection_found(self, detections: List[DefectDetection]) -> None:
        """Handle detection found."""
        if detections:
            # Trigger alert through AlertService (handles cooldown and sound)
            self.alert_service.trigger_alert(detections[0])

    def _on_stats_updated(self, session: MonitoringSession) -> None:
        """Handle statistics update."""
        self.stats_total_label.setText(f"Total Defects: {session.total_defects}")
        self.stats_thread_label.setText(f"Thread: {session.thread_count}")
        self.stats_needle_label.setText(f"Needle: {session.needle_count}")
        self.stats_frames_label.setText(f"Frames: {session.total_frames}")

    def _on_camera_status(self, connected: bool, message: str) -> None:
        """Handle camera status change."""
        if not connected:
            self.video_widget.show_message(message, is_error=True)
            self.status_bar.showMessage(f"Camera: {message}")
            self._on_stop()

    def _on_error(self, error_message: str) -> None:
        """Handle error from detection pipeline."""
        QMessageBox.warning(self, "Warning", error_message)
        self.status_bar.showMessage(f"Error: {error_message}")

    def _trigger_alert(self) -> None:
        """Trigger visual alert indicator."""
        self._alert_active = True
        self.alert_indicator.setStyleSheet("font-size: 24px; color: #ff0000; padding: 10px;")
        self.dismiss_button.setEnabled(True)

        # Flash effect
        if self._alert_timer is None:
            self._alert_timer = QTimer()
            self._alert_timer.timeout.connect(self._flash_alert)
            self._alert_timer.start(500)

    def _flash_alert(self) -> None:
        """Flash the alert indicator."""
        if not self._alert_active:
            return

        current_style = self.alert_indicator.styleSheet()
        if "ff0000" in current_style:
            self.alert_indicator.setStyleSheet("font-size: 24px; color: #ff6666; padding: 10px;")
        else:
            self.alert_indicator.setStyleSheet("font-size: 24px; color: #ff0000; padding: 10px;")

    def _on_dismiss_alert(self) -> None:
        """Handle alert dismiss."""
        self._alert_active = False

        if self._alert_timer is not None:
            self._alert_timer.stop()
            self._alert_timer = None

        self.alert_indicator.setStyleSheet("font-size: 24px; color: #cccccc; padding: 10px;")
        self.dismiss_button.setEnabled(False)

        # Dismiss in alert service as well
        self.alert_service.dismiss_alert()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Handle window close event."""
        # Stop detection if running
        if self.pipeline.is_running():
            self.pipeline.stop()

        # Clean up
        self.pipeline.cleanup()

        event.accept()
