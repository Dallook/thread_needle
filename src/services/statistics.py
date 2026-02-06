"""Statistics service for tracking detection metrics."""

from typing import Optional
from datetime import datetime

from PySide6.QtCore import QObject, Signal

from src.models import DefectDetection, DefectType, MonitoringSession


class StatisticsSignals(QObject):
    """Signals for statistics events."""

    # Session started
    session_started = Signal()

    # Session ended with final stats
    session_ended = Signal(object)  # MonitoringSession

    # Detection recorded
    detection_recorded = Signal(object)  # DefectDetection

    # Statistics updated
    stats_updated = Signal(object)  # MonitoringSession


class StatisticsService:
    """Service for tracking and managing detection statistics."""

    def __init__(self):
        """Initialize the statistics service."""
        self.signals = StatisticsSignals()
        self._session: MonitoringSession = MonitoringSession()
        self._last_session: Optional[MonitoringSession] = None

    def start_session(self) -> None:
        """Start a new monitoring session."""
        # Save previous session if exists
        if self._session.is_active:
            self._session.stop()
            self._last_session = self._session

        # Create new session
        self._session = MonitoringSession()
        self._session.start()
        self.signals.session_started.emit()
        self.signals.stats_updated.emit(self._session)

    def end_session(self) -> MonitoringSession:
        """End the current monitoring session.

        Returns:
            The completed MonitoringSession with final statistics.
        """
        self._session.stop()
        self._last_session = self._session

        self.signals.session_ended.emit(self._session)
        self.signals.stats_updated.emit(self._session)

        return self._session

    def record_detection(self, detection: DefectDetection) -> None:
        """Record a detection in the current session.

        Args:
            detection: The DefectDetection to record.
        """
        if not self._session.is_active:
            return

        self._session.record_detection(detection.defect_type)
        self.signals.detection_recorded.emit(detection)
        self.signals.stats_updated.emit(self._session)

    def record_frame(self) -> None:
        """Record a processed frame."""
        if not self._session.is_active:
            return

        self._session.record_frame()

    def get_current_stats(self) -> MonitoringSession:
        """Get current session statistics.

        Returns:
            Current MonitoringSession.
        """
        return self._session

    def get_last_session(self) -> Optional[MonitoringSession]:
        """Get the last completed session.

        Returns:
            Last completed MonitoringSession or None.
        """
        return self._last_session

    def is_session_active(self) -> bool:
        """Check if a session is currently active.

        Returns:
            True if session is active, False otherwise.
        """
        return self._session.is_active

    def get_thread_count(self) -> int:
        """Get current thread defect count."""
        return self._session.thread_count

    def get_needle_count(self) -> int:
        """Get current needle defect count."""
        return self._session.needle_count

    def get_total_defects(self) -> int:
        """Get total defect count."""
        return self._session.total_defects

    def get_total_frames(self) -> int:
        """Get total processed frames."""
        return self._session.total_frames

    def get_session_duration(self) -> float:
        """Get current session duration in seconds."""
        return self._session.duration_seconds

    def get_fps(self) -> float:
        """Calculate current frames per second.

        Returns:
            Frames per second, or 0 if no duration.
        """
        duration = self._session.duration_seconds
        if duration > 0:
            return self._session.total_frames / duration
        return 0.0

    def get_defect_rate(self) -> float:
        """Calculate defect rate per frame.

        Returns:
            Defects per frame ratio, or 0 if no frames.
        """
        if self._session.total_frames > 0:
            return self._session.total_defects / self._session.total_frames
        return 0.0

    def reset(self) -> None:
        """Reset all statistics."""
        self._session = MonitoringSession()
        self._last_session = None
        self.signals.stats_updated.emit(self._session)
