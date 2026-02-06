"""Data models for Real-time Defect Detection System."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class DefectType(Enum):
    """Types of defects that can be detected."""
    THREAD = "thread"
    NEEDLE = "needle"


class CameraSourceType(Enum):
    """Types of camera sources."""
    USB = "usb"
    IP = "ip"


@dataclass
class BoundingBox:
    """Represents a bounding box for detected defects."""
    x: int
    y: int
    width: int
    height: int

    @property
    def x2(self) -> int:
        """Right edge x coordinate."""
        return self.x + self.width

    @property
    def y2(self) -> int:
        """Bottom edge y coordinate."""
        return self.y + self.height

    def to_tuple(self) -> tuple[int, int, int, int]:
        """Return as (x, y, width, height) tuple."""
        return (self.x, self.y, self.width, self.height)

    def to_xyxy(self) -> tuple[int, int, int, int]:
        """Return as (x1, y1, x2, y2) tuple."""
        return (self.x, self.y, self.x2, self.y2)


@dataclass
class DefectDetection:
    """Represents a single detected defect."""
    defect_type: DefectType
    confidence: float
    bbox: BoundingBox
    timestamp: datetime = field(default_factory=datetime.now)

    def __post_init__(self):
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be between 0 and 1, got {self.confidence}")


@dataclass
class MonitoringSession:
    """Represents a monitoring session with statistics."""
    is_active: bool = False
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    thread_count: int = 0
    needle_count: int = 0
    total_frames: int = 0

    @property
    def total_defects(self) -> int:
        """Total number of defects detected."""
        return self.thread_count + self.needle_count

    @property
    def duration_seconds(self) -> float:
        """Duration of the session in seconds."""
        if self.start_time is None:
            return 0.0
        end = self.end_time or datetime.now()
        return (end - self.start_time).total_seconds()

    def start(self) -> None:
        """Start the monitoring session."""
        self.is_active = True
        self.start_time = datetime.now()
        self.end_time = None
        self.thread_count = 0
        self.needle_count = 0
        self.total_frames = 0

    def stop(self) -> None:
        """Stop the monitoring session."""
        self.is_active = False
        self.end_time = datetime.now()

    def record_detection(self, defect_type: DefectType) -> None:
        """Record a detection of the given defect type."""
        if defect_type == DefectType.THREAD:
            self.thread_count += 1
        elif defect_type == DefectType.NEEDLE:
            self.needle_count += 1

    def record_frame(self) -> None:
        """Increment the frame counter."""
        self.total_frames += 1


@dataclass
class CameraSource:
    """Represents a camera source configuration."""
    source_type: CameraSourceType
    source_value: str
    resolution: tuple[int, int] = (1280, 720)
    is_connected: bool = False

    @classmethod
    def from_string(cls, source: str) -> "CameraSource":
        """Create a CameraSource from a string (USB index or RTSP URL)."""
        if source.startswith("rtsp://") or source.startswith("http://"):
            return cls(
                source_type=CameraSourceType.IP,
                source_value=source
            )
        else:
            return cls(
                source_type=CameraSourceType.USB,
                source_value=source
            )


@dataclass
class AppConfig:
    """Application configuration."""
    camera_source: str = "0"
    confidence_threshold: float = 0.5
    model_path: str = "best.pt"
    alert_sound_enabled: bool = True
    alert_sound_path: str = "assets/sounds/alert.wav"

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "camera_source": self.camera_source,
            "confidence_threshold": self.confidence_threshold,
            "model_path": self.model_path,
            "alert_sound_enabled": self.alert_sound_enabled,
            "alert_sound_path": self.alert_sound_path,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AppConfig":
        """Create from dictionary."""
        return cls(
            camera_source=data.get("camera_source", "0"),
            confidence_threshold=data.get("confidence_threshold", 0.5),
            model_path=data.get("model_path", "best.pt"),
            alert_sound_enabled=data.get("alert_sound_enabled", True),
            alert_sound_path=data.get("alert_sound_path", "assets/sounds/alert.wav"),
        )


__all__ = [
    "DefectType",
    "CameraSourceType",
    "BoundingBox",
    "DefectDetection",
    "MonitoringSession",
    "CameraSource",
    "AppConfig",
]
