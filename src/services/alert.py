"""Alert service for visual and audio notifications."""

import os
import threading
from typing import Optional, Callable

from PySide6.QtCore import QObject, Signal

from src.models import DefectDetection
from src.utils.constants import DEFAULT_ALERT_SOUND_PATH, ErrorCode, ERROR_MESSAGES


class AlertSignals(QObject):
    """Signals for alert events."""

    # Alert triggered
    alert_triggered = Signal(object)  # DefectDetection

    # Alert dismissed
    alert_dismissed = Signal()


class AlertService:
    """Service for managing visual and audio alerts on defect detection."""

    def __init__(self):
        """Initialize the alert service."""
        self.signals = AlertSignals()

        self._sound_enabled: bool = True
        self._sound_path: str = DEFAULT_ALERT_SOUND_PATH
        self._alert_active: bool = False
        self._last_detection: Optional[DefectDetection] = None

        # Cooldown to prevent alert spam (milliseconds)
        self._cooldown_ms: int = 1000
        self._last_alert_time: float = 0

    def trigger_alert(self, detection: DefectDetection) -> None:
        """Trigger an alert for a detected defect.

        Args:
            detection: The detected defect information.
        """
        import time

        current_time = time.time() * 1000  # Convert to ms

        # Check cooldown
        if current_time - self._last_alert_time < self._cooldown_ms:
            return

        self._last_alert_time = current_time
        self._alert_active = True
        self._last_detection = detection

        # Emit signal for visual alert
        self.signals.alert_triggered.emit(detection)

        # Play sound in separate thread to avoid blocking
        if self._sound_enabled:
            self._play_sound_async()

    def dismiss_alert(self) -> None:
        """Dismiss the current alert."""
        self._alert_active = False
        self._last_detection = None
        self.signals.alert_dismissed.emit()

    def set_sound_enabled(self, enabled: bool) -> None:
        """Enable or disable sound alerts.

        Args:
            enabled: True to enable sound, False to disable.
        """
        self._sound_enabled = enabled

    def is_sound_enabled(self) -> bool:
        """Check if sound alerts are enabled.

        Returns:
            True if sound is enabled, False otherwise.
        """
        return self._sound_enabled

    def set_sound_path(self, path: str) -> None:
        """Set the path to the alert sound file.

        Args:
            path: Path to the WAV sound file.
        """
        self._sound_path = path

    def get_sound_path(self) -> str:
        """Get the current alert sound path.

        Returns:
            Path to the alert sound file.
        """
        return self._sound_path

    def is_alert_active(self) -> bool:
        """Check if an alert is currently active.

        Returns:
            True if alert is active, False otherwise.
        """
        return self._alert_active

    def get_last_detection(self) -> Optional[DefectDetection]:
        """Get the last detection that triggered an alert.

        Returns:
            Last DefectDetection or None.
        """
        return self._last_detection

    def set_cooldown(self, cooldown_ms: int) -> None:
        """Set the cooldown period between alerts.

        Args:
            cooldown_ms: Cooldown in milliseconds.
        """
        self._cooldown_ms = cooldown_ms

    def _play_sound_async(self) -> None:
        """Play alert sound asynchronously."""
        thread = threading.Thread(target=self._play_sound, daemon=True)
        thread.start()

    def _play_sound(self) -> None:
        """Play the alert sound (blocking)."""
        try:
            # Check if sound file exists
            if not os.path.exists(self._sound_path):
                print(f"Warning: {ERROR_MESSAGES[ErrorCode.SOUND_FILE_NOT_FOUND]}: {self._sound_path}")
                # Fall back to system beep
                self._play_system_beep()
                return

            # Use winsound on Windows
            import winsound
            winsound.PlaySound(self._sound_path, winsound.SND_FILENAME | winsound.SND_ASYNC)

        except Exception as e:
            print(f"Error playing sound: {e}")
            self._play_system_beep()

    def _play_system_beep(self) -> None:
        """Play a system beep as fallback."""
        try:
            import winsound
            winsound.Beep(1000, 200)  # 1000 Hz for 200 ms
        except Exception as e:
            print(f"Error playing beep: {e}")
