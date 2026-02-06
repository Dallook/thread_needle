"""Unit tests for StatisticsService."""

import pytest
from datetime import datetime
from unittest.mock import Mock

from src.models import DefectType, DefectDetection, BoundingBox, MonitoringSession
from src.services.statistics import StatisticsService


class TestMonitoringSession:
    """Tests for MonitoringSession class."""

    def test_init(self):
        """Test MonitoringSession initialization."""
        session = MonitoringSession()

        assert session.is_active is False
        assert session.start_time is None
        assert session.end_time is None
        assert session.thread_count == 0
        assert session.needle_count == 0
        assert session.total_frames == 0

    def test_total_defects_property(self):
        """Test total_defects calculation."""
        session = MonitoringSession()
        session.thread_count = 5
        session.needle_count = 3

        assert session.total_defects == 8

    def test_start_session(self):
        """Test starting a session."""
        session = MonitoringSession()
        session.start()

        assert session.is_active is True
        assert session.start_time is not None
        assert session.thread_count == 0
        assert session.needle_count == 0

    def test_stop_session(self):
        """Test stopping a session."""
        session = MonitoringSession()
        session.start()
        session.stop()

        assert session.is_active is False
        assert session.end_time is not None

    def test_record_thread_detection(self):
        """Test recording thread detection."""
        session = MonitoringSession()
        session.start()
        session.record_detection(DefectType.THREAD)

        assert session.thread_count == 1
        assert session.needle_count == 0

    def test_record_needle_detection(self):
        """Test recording needle detection."""
        session = MonitoringSession()
        session.start()
        session.record_detection(DefectType.NEEDLE)

        assert session.thread_count == 0
        assert session.needle_count == 1

    def test_record_frame(self):
        """Test recording frames."""
        session = MonitoringSession()
        session.start()
        session.record_frame()
        session.record_frame()
        session.record_frame()

        assert session.total_frames == 3

    def test_duration_seconds_not_started(self):
        """Test duration when session not started."""
        session = MonitoringSession()
        assert session.duration_seconds == 0.0

    def test_duration_seconds_active(self):
        """Test duration when session is active."""
        session = MonitoringSession()
        session.start()

        # Duration should be > 0
        assert session.duration_seconds >= 0


class TestStatisticsService:
    """Tests for StatisticsService class."""

    def test_init(self):
        """Test StatisticsService initialization."""
        service = StatisticsService()

        assert service._session is not None
        assert service._last_session is None

    def test_start_session(self):
        """Test starting a session through service."""
        service = StatisticsService()
        service.start_session()

        assert service.is_session_active() is True

    def test_end_session(self):
        """Test ending a session through service."""
        service = StatisticsService()
        service.start_session()
        result = service.end_session()

        assert service.is_session_active() is False
        assert result is not None
        assert service.get_last_session() is not None

    def test_record_detection(self, sample_detection):
        """Test recording detection through service."""
        service = StatisticsService()
        service.start_session()
        service.record_detection(sample_detection)

        assert service.get_thread_count() == 1

    def test_record_detection_inactive_session(self, sample_detection):
        """Test recording detection when session not active."""
        service = StatisticsService()
        # Don't start session
        service.record_detection(sample_detection)

        assert service.get_thread_count() == 0

    def test_record_frame(self):
        """Test recording frame through service."""
        service = StatisticsService()
        service.start_session()
        service.record_frame()
        service.record_frame()

        assert service.get_total_frames() == 2

    def test_get_current_stats(self):
        """Test getting current statistics."""
        service = StatisticsService()
        service.start_session()

        stats = service.get_current_stats()

        assert isinstance(stats, MonitoringSession)
        assert stats.is_active is True

    def test_get_total_defects(self, sample_detection):
        """Test getting total defects."""
        service = StatisticsService()
        service.start_session()
        service.record_detection(sample_detection)
        service.record_detection(sample_detection)

        assert service.get_total_defects() == 2

    def test_get_fps_no_frames(self):
        """Test FPS calculation with no frames."""
        service = StatisticsService()
        service.start_session()

        assert service.get_fps() == 0.0

    def test_get_defect_rate_no_frames(self):
        """Test defect rate with no frames."""
        service = StatisticsService()
        service.start_session()

        assert service.get_defect_rate() == 0.0

    def test_reset(self):
        """Test resetting statistics."""
        service = StatisticsService()
        service.start_session()
        service.record_frame()
        service.reset()

        assert service.get_total_frames() == 0
        assert service.is_session_active() is False
        assert service.get_last_session() is None
