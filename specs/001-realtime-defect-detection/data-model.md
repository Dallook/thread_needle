# Data Model: Real-time Defect Detection System

**Feature**: 001-realtime-defect-detection
**Date**: 2026-02-04

## Entities

### 1. DefectDetection

단일 불량 탐지 결과를 나타냄.

| Field | Type | Description | Validation |
|-------|------|-------------|------------|
| `defect_type` | str | 불량 유형 ("thread" 또는 "needle") | enum: ["thread", "needle"] |
| `confidence` | float | 탐지 신뢰도 (0.0 ~ 1.0) | 0.0 <= value <= 1.0 |
| `bbox` | BoundingBox | 바운딩 박스 좌표 | 유효한 좌표 범위 |
| `timestamp` | datetime | 탐지 시각 | not null |

### 2. BoundingBox

화면상의 바운딩 박스 좌표.

| Field | Type | Description | Validation |
|-------|------|-------------|------------|
| `x` | int | 좌상단 X 좌표 (픽셀) | >= 0 |
| `y` | int | 좌상단 Y 좌표 (픽셀) | >= 0 |
| `width` | int | 박스 너비 (픽셀) | > 0 |
| `height` | int | 박스 높이 (픽셀) | > 0 |

### 3. MonitoringSession

모니터링 세션 상태 및 통계.

| Field | Type | Description | Validation |
|-------|------|-------------|------------|
| `is_active` | bool | 세션 활성화 상태 | - |
| `start_time` | datetime | 세션 시작 시각 | not null when active |
| `end_time` | datetime | 세션 종료 시각 | null when active |
| `thread_count` | int | thread 불량 탐지 횟수 | >= 0 |
| `needle_count` | int | needle 불량 탐지 횟수 | >= 0 |
| `total_frames` | int | 처리된 총 프레임 수 | >= 0 |

### 4. CameraSource

카메라 소스 정보.

| Field | Type | Description | Validation |
|-------|------|-------------|------------|
| `source_type` | str | 소스 유형 ("usb" 또는 "ip") | enum: ["usb", "ip"] |
| `source_value` | str | USB 인덱스 또는 RTSP URL | not empty |
| `resolution` | tuple[int, int] | 해상도 (width, height) | width >= 1280, height >= 720 |
| `is_connected` | bool | 연결 상태 | - |

### 5. AppConfig

애플리케이션 설정.

| Field | Type | Description | Default |
|-------|------|-------------|---------|
| `camera_source` | str | 카메라 소스 | "0" (첫 번째 USB 카메라) |
| `confidence_threshold` | float | 알림 발생 신뢰도 임계값 | 0.5 |
| `model_path` | str | YOLO 모델 파일 경로 | "best.pt" |
| `alert_sound_enabled` | bool | 소리 알림 활성화 | True |
| `alert_sound_path` | str | 알림 사운드 파일 경로 | "assets/sounds/alert.wav" |

---

## Relationships

```
MonitoringSession
    └── contains many → DefectDetection (in-memory only, not persisted)

CameraSource
    └── provides frames to → Detection Pipeline

AppConfig
    └── configures → Detection Pipeline, Alert Service
```

---

## State Transitions

### MonitoringSession States

```
[Idle] ──(start)──> [Active] ──(stop)──> [Stopped]
                       │
                       └──(camera disconnect)──> [Paused] ──(reconnect)──> [Active]
```

| State | Description |
|-------|-------------|
| Idle | 초기 상태, 모니터링 시작 전 |
| Active | 카메라 캡처 및 탐지 진행 중 |
| Paused | 카메라 연결 끊김으로 일시 중지 |
| Stopped | 세션 종료됨 (통계 확인 가능) |

### CameraSource States

```
[Disconnected] ──(connect)──> [Connected] ──(disconnect/error)──> [Disconnected]
```

---

## Python Dataclass Definitions

```python
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

class DefectType(Enum):
    THREAD = "thread"
    NEEDLE = "needle"

class CameraSourceType(Enum):
    USB = "usb"
    IP = "ip"

@dataclass
class BoundingBox:
    x: int
    y: int
    width: int
    height: int

@dataclass
class DefectDetection:
    defect_type: DefectType
    confidence: float
    bbox: BoundingBox
    timestamp: datetime = field(default_factory=datetime.now)

@dataclass
class MonitoringSession:
    is_active: bool = False
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    thread_count: int = 0
    needle_count: int = 0
    total_frames: int = 0

    @property
    def total_defects(self) -> int:
        return self.thread_count + self.needle_count

@dataclass
class CameraSource:
    source_type: CameraSourceType
    source_value: str
    resolution: tuple[int, int] = (1280, 720)
    is_connected: bool = False

@dataclass
class AppConfig:
    camera_source: str = "0"
    confidence_threshold: float = 0.5
    model_path: str = "best.pt"
    alert_sound_enabled: bool = True
    alert_sound_path: str = "assets/sounds/alert.wav"
```

---

## Notes

- 현재 버전에서는 DefectDetection을 영구 저장하지 않음 (FR-016)
- MonitoringSession 통계는 메모리에만 유지되며 세션 종료 시 표시용으로만 보존
- 추후 로그 저장 기능 추가 시 DefectDetection에 `id`, `session_id` 필드 추가 예정
