# Internal API Contracts: Real-time Defect Detection System

**Feature**: 001-realtime-defect-detection
**Date**: 2026-02-04

이 문서는 애플리케이션 내부 모듈 간의 인터페이스 계약을 정의합니다.
(외부 REST API가 없는 데스크톱 애플리케이션)

---

## 1. Detector Service

### Interface: `IDetector`

```python
from abc import ABC, abstractmethod
from typing import List
from models import DefectDetection

class IDetector(ABC):
    @abstractmethod
    def load_model(self, model_path: str) -> bool:
        """
        YOLO 모델을 로드합니다.

        Args:
            model_path: 모델 파일 경로 (best.pt)

        Returns:
            성공 여부

        Raises:
            FileNotFoundError: 모델 파일이 없을 때
            RuntimeError: 모델 로드 실패 시
        """
        pass

    @abstractmethod
    def detect(self, frame: np.ndarray, confidence_threshold: float) -> List[DefectDetection]:
        """
        단일 프레임에서 불량을 탐지합니다.

        Args:
            frame: BGR 형식의 이미지 (numpy array, shape: H x W x 3)
            confidence_threshold: 최소 신뢰도 (0.0 ~ 1.0)

        Returns:
            탐지된 불량 목록

        Performance:
            - 720p 프레임 기준 < 66ms (15 FPS 유지)
        """
        pass

    @abstractmethod
    def is_loaded(self) -> bool:
        """모델 로드 상태를 반환합니다."""
        pass
```

---

## 2. Camera Service

### Interface: `ICamera`

```python
from abc import ABC, abstractmethod
from typing import Optional, Tuple
import numpy as np

class ICamera(ABC):
    @abstractmethod
    def connect(self, source: str) -> bool:
        """
        카메라에 연결합니다.

        Args:
            source: USB 인덱스 ("0", "1", ...) 또는 RTSP URL

        Returns:
            연결 성공 여부
        """
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """카메라 연결을 해제합니다."""
        pass

    @abstractmethod
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        현재 프레임을 읽습니다.

        Returns:
            (성공 여부, BGR 형식 프레임 또는 None)
        """
        pass

    @abstractmethod
    def is_connected(self) -> bool:
        """연결 상태를 반환합니다."""
        pass

    @abstractmethod
    def get_resolution(self) -> Tuple[int, int]:
        """현재 해상도 (width, height)를 반환합니다."""
        pass

    @abstractmethod
    def set_resolution(self, width: int, height: int) -> bool:
        """해상도를 설정합니다."""
        pass
```

---

## 3. Alert Service

### Interface: `IAlertService`

```python
from abc import ABC, abstractmethod
from models import DefectDetection

class IAlertService(ABC):
    @abstractmethod
    def trigger_alert(self, detection: DefectDetection) -> None:
        """
        불량 탐지에 대한 알림을 발생시킵니다.

        Args:
            detection: 탐지된 불량 정보

        Behavior:
            - 시각적 알림: UI에 신호 전송
            - 청각적 알림: 사운드 재생 (활성화된 경우)
        """
        pass

    @abstractmethod
    def dismiss_alert(self) -> None:
        """현재 알림을 해제합니다."""
        pass

    @abstractmethod
    def set_sound_enabled(self, enabled: bool) -> None:
        """소리 알림 활성화/비활성화."""
        pass

    @abstractmethod
    def set_sound_path(self, path: str) -> None:
        """알림 사운드 파일 경로 설정."""
        pass
```

---

## 4. Statistics Service

### Interface: `IStatisticsService`

```python
from abc import ABC, abstractmethod
from models import DefectDetection, MonitoringSession

class IStatisticsService(ABC):
    @abstractmethod
    def start_session(self) -> None:
        """새 모니터링 세션을 시작합니다."""
        pass

    @abstractmethod
    def end_session(self) -> MonitoringSession:
        """세션을 종료하고 최종 통계를 반환합니다."""
        pass

    @abstractmethod
    def record_detection(self, detection: DefectDetection) -> None:
        """탐지 결과를 기록합니다."""
        pass

    @abstractmethod
    def record_frame(self) -> None:
        """처리된 프레임 카운트를 증가시킵니다."""
        pass

    @abstractmethod
    def get_current_stats(self) -> MonitoringSession:
        """현재 세션 통계를 반환합니다."""
        pass
```

---

## 5. PyQt Signals (UI Communication)

### DetectionWorker Signals

```python
from PyQt6.QtCore import pyqtSignal, QObject

class DetectionSignals(QObject):
    # 프레임 처리 완료 (오버레이가 그려진 프레임)
    frame_ready = pyqtSignal(np.ndarray)  # BGR frame

    # 불량 탐지됨
    detection_found = pyqtSignal(list)  # List[DefectDetection]

    # 통계 업데이트
    stats_updated = pyqtSignal(object)  # MonitoringSession

    # 카메라 상태 변경
    camera_status_changed = pyqtSignal(bool, str)  # (connected, message)

    # 에러 발생
    error_occurred = pyqtSignal(str)  # error message
```

---

## 6. Configuration Service

### Interface: `IConfigService`

```python
from abc import ABC, abstractmethod
from models import AppConfig

class IConfigService(ABC):
    @abstractmethod
    def load(self) -> AppConfig:
        """설정을 파일에서 로드합니다. 없으면 기본값 반환."""
        pass

    @abstractmethod
    def save(self, config: AppConfig) -> None:
        """설정을 파일에 저장합니다."""
        pass

    @abstractmethod
    def get_default(self) -> AppConfig:
        """기본 설정을 반환합니다."""
        pass
```

---

## Error Codes

| Code | Name | Description |
|------|------|-------------|
| E001 | MODEL_NOT_FOUND | 모델 파일(best.pt)을 찾을 수 없음 |
| E002 | MODEL_LOAD_FAILED | 모델 로드 실패 (형식 오류 등) |
| E003 | CAMERA_CONNECT_FAILED | 카메라 연결 실패 |
| E004 | CAMERA_DISCONNECTED | 카메라 연결이 끊어짐 |
| E005 | CUDA_NOT_AVAILABLE | NVIDIA GPU/CUDA를 사용할 수 없음 |
| E006 | SOUND_FILE_NOT_FOUND | 알림 사운드 파일을 찾을 수 없음 |
