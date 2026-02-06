"""Settings dialog for configuring camera and detection parameters."""

from typing import Optional, List

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QComboBox,
    QSlider,
    QPushButton,
    QGroupBox,
    QFormLayout,
    QCheckBox,
    QFileDialog,
    QMessageBox,
)

from src.models import AppConfig
from src.services.camera import CameraService
from src.utils.config import ConfigService


class SettingsDialog(QDialog):
    """Dialog for configuring application settings."""

    def __init__(
        self,
        config: AppConfig,
        config_service: ConfigService,
        parent: Optional["QWidget"] = None
    ):
        super().__init__(parent)
        self.config = config
        self.config_service = config_service
        self._original_config = AppConfig(
            camera_source=config.camera_source,
            confidence_threshold=config.confidence_threshold,
            model_path=config.model_path,
            alert_sound_enabled=config.alert_sound_enabled,
            alert_sound_path=config.alert_sound_path,
        )

        self._setup_ui()
        self._load_settings()
        self._connect_signals()

    def _setup_ui(self) -> None:
        """Set up the dialog UI."""
        self.setWindowTitle("Settings")
        self.setMinimumWidth(400)
        self.setModal(True)

        layout = QVBoxLayout(self)

        # Camera settings group
        camera_group = QGroupBox("Camera Settings")
        camera_layout = QFormLayout(camera_group)

        # Camera source selection
        self.camera_combo = QComboBox()
        self.camera_combo.setEditable(True)
        self._populate_cameras()
        camera_layout.addRow("Camera Source:", self.camera_combo)

        # Refresh cameras button
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self._populate_cameras)
        camera_layout.addRow("", refresh_btn)

        layout.addWidget(camera_group)

        # Detection settings group
        detection_group = QGroupBox("Detection Settings")
        detection_layout = QFormLayout(detection_group)

        # Confidence threshold
        threshold_layout = QHBoxLayout()
        self.threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_slider.setMinimum(10)
        self.threshold_slider.setMaximum(100)
        self.threshold_slider.setTickInterval(10)
        self.threshold_slider.setTickPosition(QSlider.TickPosition.TicksBelow)

        self.threshold_label = QLabel("50%")
        self.threshold_label.setMinimumWidth(40)

        threshold_layout.addWidget(self.threshold_slider)
        threshold_layout.addWidget(self.threshold_label)
        detection_layout.addRow("Confidence Threshold:", threshold_layout)

        # Model path
        model_layout = QHBoxLayout()
        self.model_path_edit = QLineEdit()
        self.model_path_edit.setReadOnly(True)
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_model)
        model_layout.addWidget(self.model_path_edit)
        model_layout.addWidget(browse_btn)
        detection_layout.addRow("Model Path:", model_layout)

        layout.addWidget(detection_group)

        # Alert settings group
        alert_group = QGroupBox("Alert Settings")
        alert_layout = QFormLayout(alert_group)

        # Sound enabled
        self.sound_enabled_check = QCheckBox("Enable Sound Alerts")
        alert_layout.addRow("", self.sound_enabled_check)

        # Sound path
        sound_layout = QHBoxLayout()
        self.sound_path_edit = QLineEdit()
        self.sound_path_edit.setReadOnly(True)
        sound_browse_btn = QPushButton("Browse...")
        sound_browse_btn.clicked.connect(self._browse_sound)
        sound_layout.addWidget(self.sound_path_edit)
        sound_layout.addWidget(sound_browse_btn)
        alert_layout.addRow("Sound File:", sound_layout)

        layout.addWidget(alert_group)

        # Dialog buttons
        button_layout = QHBoxLayout()
        button_layout.addStretch()

        self.save_btn = QPushButton("Save")
        self.save_btn.setDefault(True)
        self.cancel_btn = QPushButton("Cancel")
        self.reset_btn = QPushButton("Reset to Defaults")

        button_layout.addWidget(self.reset_btn)
        button_layout.addWidget(self.cancel_btn)
        button_layout.addWidget(self.save_btn)

        layout.addLayout(button_layout)

    def _connect_signals(self) -> None:
        """Connect widget signals."""
        self.threshold_slider.valueChanged.connect(self._on_threshold_changed)
        self.save_btn.clicked.connect(self._on_save)
        self.cancel_btn.clicked.connect(self.reject)
        self.reset_btn.clicked.connect(self._on_reset)

    def _populate_cameras(self) -> None:
        """Populate camera dropdown with available cameras."""
        current_text = self.camera_combo.currentText()
        self.camera_combo.clear()

        # Add available USB cameras
        available = CameraService.list_available_cameras()
        for idx in available:
            self.camera_combo.addItem(f"USB Camera {idx}", str(idx))

        # Add option for IP camera
        self.camera_combo.addItem("IP Camera (Enter URL)...", "rtsp://")

        # Restore previous selection if possible
        if current_text:
            idx = self.camera_combo.findText(current_text)
            if idx >= 0:
                self.camera_combo.setCurrentIndex(idx)
            else:
                self.camera_combo.setEditText(current_text)

    def _load_settings(self) -> None:
        """Load current settings into widgets."""
        # Camera source
        if self.config.camera_source.startswith("rtsp://"):
            self.camera_combo.setEditText(self.config.camera_source)
        else:
            idx = self.camera_combo.findData(self.config.camera_source)
            if idx >= 0:
                self.camera_combo.setCurrentIndex(idx)
            else:
                self.camera_combo.setEditText(self.config.camera_source)

        # Confidence threshold
        self.threshold_slider.setValue(int(self.config.confidence_threshold * 100))
        self._on_threshold_changed(int(self.config.confidence_threshold * 100))

        # Model path
        self.model_path_edit.setText(self.config.model_path)

        # Alert settings
        self.sound_enabled_check.setChecked(self.config.alert_sound_enabled)
        self.sound_path_edit.setText(self.config.alert_sound_path)

    def _on_threshold_changed(self, value: int) -> None:
        """Handle threshold slider change."""
        self.threshold_label.setText(f"{value}%")

    def _browse_model(self) -> None:
        """Browse for model file."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Model File",
            "",
            "PyTorch Model (*.pt);;All Files (*.*)"
        )
        if path:
            self.model_path_edit.setText(path)

    def _browse_sound(self) -> None:
        """Browse for sound file."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Sound File",
            "",
            "WAV Files (*.wav);;All Files (*.*)"
        )
        if path:
            self.sound_path_edit.setText(path)

    def _on_save(self) -> None:
        """Save settings and close dialog."""
        # Get camera source - prioritize typed text for RTSP URLs
        typed_text = self.camera_combo.currentText()
        camera_data = self.camera_combo.currentData()

        # If user typed an RTSP/HTTP URL, use that regardless of dropdown selection
        if typed_text.startswith("rtsp://") or typed_text.startswith("http://"):
            camera_source = typed_text
        elif camera_data and camera_data != "rtsp://":
            camera_source = camera_data
        else:
            camera_source = typed_text

        # Update config
        self.config.camera_source = camera_source
        self.config.confidence_threshold = self.threshold_slider.value() / 100.0
        self.config.model_path = self.model_path_edit.text()
        self.config.alert_sound_enabled = self.sound_enabled_check.isChecked()
        self.config.alert_sound_path = self.sound_path_edit.text()

        # Save to file
        try:
            self.config_service.save(self.config)
            self.accept()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save settings: {e}")

    def _on_reset(self) -> None:
        """Reset settings to defaults."""
        default_config = self.config_service.get_default()

        self.camera_combo.setEditText(default_config.camera_source)
        self.threshold_slider.setValue(int(default_config.confidence_threshold * 100))
        self.model_path_edit.setText(default_config.model_path)
        self.sound_enabled_check.setChecked(default_config.alert_sound_enabled)
        self.sound_path_edit.setText(default_config.alert_sound_path)

    def get_config(self) -> AppConfig:
        """Get the current configuration.

        Returns:
            Updated AppConfig instance.
        """
        return self.config
