# Implementation Plan: Real-time Defect Detection System

**Branch**: `001-realtime-defect-detection` | **Date**: 2026-02-04 | **Spec**: [spec.md](./spec.md)
**Input**: Feature specification from `/specs/001-realtime-defect-detection/spec.md`

## Summary

실시간 카메라 기반 불량 탐지 시스템. 기존 YOLO 모델(best.pt)을 사용하여 thread/needle 불량을 실시간으로 탐지하고, Windows 데스크톱 GUI 애플리케이션으로 시각적/청각적 알림을 제공한다.

## Technical Context

**Language/Version**: Python 3.11+
**Primary Dependencies**:
- OpenCV (cv2) - 카메라 캡처 및 영상 처리
- Ultralytics YOLO - 객체 탐지 추론
- PyQt6 또는 tkinter - Windows GUI
- pygame 또는 winsound - 오디오 알림
- CUDA Toolkit - GPU 가속

**Storage**: N/A (현재 버전에서는 로그 저장 안함)
**Testing**: pytest + pytest-qt (GUI 테스트)
**Target Platform**: Windows 10/11 with NVIDIA GPU (CUDA)
**Project Type**: single (단일 데스크톱 애플리케이션)
**Performance Goals**: 15+ FPS 실시간 처리, 500ms 이내 탐지 응답
**Constraints**: <1초 알림 지연, 720p 해상도 지원
**Scale/Scope**: 단일 사용자 워크스테이션, 단일 카메라 입력

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

Constitution이 기본 템플릿 상태이므로 특별한 제약 없음. 다음 기본 원칙 적용:
- ✅ 단일 프로젝트로 시작 (Library-First 준수)
- ✅ CLI/GUI 인터페이스 제공
- ✅ 테스트 가능한 구조
- ✅ 단순성 원칙 준수 (YAGNI)

## Project Structure

### Documentation (this feature)

```text
specs/001-realtime-defect-detection/
├── plan.md              # This file
├── research.md          # Phase 0 output
├── data-model.md        # Phase 1 output
├── quickstart.md        # Phase 1 output
├── contracts/           # Phase 1 output (internal API contracts)
└── tasks.md             # Phase 2 output (/speckit.tasks command)
```

### Source Code (repository root)

```text
src/
├── main.py              # Application entry point
├── models/
│   └── detector.py      # YOLO model wrapper
├── services/
│   ├── camera.py        # Camera capture service (USB/IP)
│   ├── detection.py     # Detection pipeline
│   ├── alert.py         # Visual/audio alert service
│   └── statistics.py    # Session statistics tracker
├── ui/
│   ├── main_window.py   # Main application window
│   ├── video_widget.py  # Live video display with overlays
│   ├── stats_panel.py   # Statistics display panel
│   └── settings_dialog.py # Camera/threshold settings
└── utils/
    ├── config.py        # Configuration management
    └── constants.py     # Application constants

tests/
├── unit/
│   ├── test_detector.py
│   ├── test_camera.py
│   └── test_statistics.py
├── integration/
│   └── test_detection_pipeline.py
└── conftest.py          # pytest fixtures

assets/
└── sounds/
    └── alert.wav        # Default alert sound

best.pt                  # Pre-trained YOLO model (provided)
requirements.txt         # Python dependencies
```

**Structure Decision**: Single project 구조 선택. 데스크톱 애플리케이션으로서 프론트엔드/백엔드 분리가 불필요하며, 모든 기능이 단일 프로세스에서 실행됨.

## Complexity Tracking

> 위반 사항 없음 - 단순한 단일 프로젝트 구조 사용
