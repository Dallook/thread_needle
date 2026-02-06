# Research: Real-time Defect Detection System

**Feature**: 001-realtime-defect-detection
**Date**: 2026-02-04

## 1. GUI Framework Selection

### Decision: PyQt6

### Rationale
- Windows 데스크톱 애플리케이션에 최적화된 성숙한 프레임워크
- OpenCV와의 통합이 용이 (QImage/QPixmap 변환)
- 실시간 비디오 스트리밍을 위한 QTimer 및 스레딩 지원
- 현대적인 UI 컴포넌트 및 스타일링 가능
- pytest-qt를 통한 테스트 지원

### Alternatives Considered
- **tkinter**: Python 기본 포함이지만 현대적 UI 구현이 제한적, OpenCV 통합이 번거로움
- **PySide6**: PyQt6와 거의 동일하나 LGPL 라이선스로 상용 배포 시 유리. 기능적으로 동등함
- **Dear PyGui**: 빠른 렌더링이지만 전통적인 Windows UI 느낌 부족

---

## 2. Camera Capture Library

### Decision: OpenCV (cv2)

### Rationale
- USB 웹캠과 IP 카메라(RTSP) 모두 단일 API로 지원
- VideoCapture 클래스로 간단한 프레임 캡처
- CUDA 가속 이미지 처리 가능 (선택적)
- 널리 사용되어 문서화 및 커뮤니티 지원 풍부

### Alternatives Considered
- **imageio**: 간단하지만 실시간 스트리밍 성능이 OpenCV보다 낮음
- **PyAV**: FFmpeg 바인딩으로 강력하지만 복잡도 증가
- **직접 RTSP 라이브러리**: 불필요한 복잡성 추가

---

## 3. Object Detection Framework

### Decision: Ultralytics YOLO (ultralytics 패키지)

### Rationale
- best.pt 모델이 YOLO 형식으로 가정 (가장 일반적인 .pt 확장자 사용 사례)
- 단일 라인으로 모델 로드 및 추론 가능: `model = YOLO('best.pt')`
- CUDA 자동 감지 및 GPU 가속 내장
- 바운딩 박스, 클래스 라벨, 신뢰도 점수 직접 반환
- 활발한 개발 및 최신 YOLO 버전 지원

### Alternatives Considered
- **PyTorch 직접 로드**: 가능하지만 전처리/후처리 직접 구현 필요
- **ONNX Runtime**: 범용적이지만 YOLO 특화 편의 기능 부족
- **TensorRT**: 최고 성능이지만 설정 복잡도 높음, 최적화 단계 필요

---

## 4. Audio Alert Implementation

### Decision: winsound (Windows 기본 모듈)

### Rationale
- Windows 전용 애플리케이션이므로 추가 의존성 불필요
- `winsound.PlaySound()` 로 WAV 파일 재생 간단
- 비동기 재생 지원 (`SND_ASYNC` 플래그)
- 시스템 기본 사운드도 사용 가능

### Alternatives Considered
- **pygame.mixer**: 크로스 플랫폼이지만 Windows 전용 앱에 과도한 의존성
- **playsound**: 간단하지만 비동기 재생 지원 제한적
- **pydub + simpleaudio**: 오디오 처리 기능이 필요 없으므로 과도함

---

## 5. Threading Strategy

### Decision: QThread + Signal/Slot 패턴

### Rationale
- PyQt6의 네이티브 스레딩 메커니즘으로 UI 블로킹 방지
- 카메라 캡처 → 탐지 → UI 업데이트 파이프라인에 적합
- Signal/Slot으로 스레드 간 안전한 통신
- GIL 영향 최소화 (대부분의 무거운 작업이 C 확장에서 수행)

### Architecture
```
[Main Thread (UI)]
       ↑ (Signal: frame_ready, detection_result)
       |
[Worker Thread]
  ├── CameraCapture: 프레임 획득 루프
  └── DetectionPipeline: YOLO 추론
```

### Alternatives Considered
- **multiprocessing**: 프로세스 간 프레임 전달 오버헤드 큼
- **asyncio**: CPU-bound 작업(추론)에 부적합
- **concurrent.futures**: 가능하지만 PyQt와의 통합이 QThread보다 번거로움

---

## 6. Configuration Management

### Decision: Python dataclass + JSON 파일

### Rationale
- 간단한 설정 (신뢰도 임계값, 카메라 소스)에 적합
- 타입 힌팅 및 기본값 지원
- 사용자가 직접 편집 가능한 JSON 형식
- 추가 의존성 불필요

### Configuration Items
- `camera_source`: str (USB index 또는 RTSP URL)
- `confidence_threshold`: float (기본값: 0.5)
- `model_path`: str (기본값: "best.pt")
- `alert_sound_enabled`: bool (기본값: True)
- `alert_sound_path`: str (기본값: "assets/sounds/alert.wav")

### Alternatives Considered
- **YAML (PyYAML)**: 추가 의존성, JSON으로 충분
- **TOML**: Python 3.11+ 기본 지원이지만 JSON이 더 보편적
- **환경 변수**: 데스크톱 앱에 부적합

---

## 7. Performance Optimization Strategy

### Decision: 프레임 스킵 + GPU 추론 최적화

### Rationale
- 15 FPS 목표 달성을 위해 모든 프레임 처리 불필요 시 스킵 가능
- YOLO 추론을 GPU에서 수행하여 CPU 부하 최소화
- 입력 이미지 크기 조정으로 추론 속도 향상 가능

### Implementation Notes
- 기본적으로 모든 프레임 처리 시도
- 추론 시간이 프레임 간격(~66ms at 15 FPS)을 초과하면 다음 프레임으로 스킵
- YOLO 모델의 `imgsz` 파라미터로 입력 크기 제어

---

## 8. Dependencies Summary

```text
# requirements.txt
ultralytics>=8.0.0      # YOLO inference
opencv-python>=4.8.0    # Camera capture and image processing
PyQt6>=6.5.0            # GUI framework
numpy>=1.24.0           # Array operations

# Development
pytest>=7.0.0           # Testing
pytest-qt>=4.2.0        # PyQt testing
```

**Note**: CUDA/cuDNN은 시스템 레벨 설치 필요 (NVIDIA GPU 드라이버 포함)
