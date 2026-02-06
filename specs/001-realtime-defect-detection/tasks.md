# Tasks: Real-time Defect Detection System

**Input**: Design documents from `/specs/001-realtime-defect-detection/`
**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/

**Tests**: 테스트는 명시적으로 요청되지 않았으므로 기본 구현 태스크만 포함합니다.

**Organization**: 태스크는 사용자 스토리별로 그룹화되어 각 스토리의 독립적인 구현 및 테스트가 가능합니다.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: 병렬 실행 가능 (다른 파일, 의존성 없음)
- **[Story]**: 해당 사용자 스토리 (예: US1, US2, US3)
- 설명에 정확한 파일 경로 포함

---

## Phase 1: Setup (프로젝트 초기화)

**Purpose**: 프로젝트 구조 생성 및 기본 설정

- [x] T001 Create project directory structure per plan.md (src/, tests/, assets/)
- [x] T002 Create requirements.txt with dependencies (ultralytics, opencv-python, PyQt6, numpy, pytest)
- [x] T003 [P] Create src/utils/constants.py with error codes and application constants
- [x] T004 [P] Create assets/sounds/ directory and add placeholder alert.wav

---

## Phase 2: Foundational (기반 컴포넌트)

**Purpose**: 모든 사용자 스토리에서 공유하는 핵심 인프라

**⚠️ CRITICAL**: 이 단계가 완료되어야 사용자 스토리 구현 시작 가능

- [x] T005 Create data models (DefectType, BoundingBox, DefectDetection, MonitoringSession, CameraSource, AppConfig) in src/models/__init__.py
- [x] T006 [P] Create src/utils/config.py with ConfigService (load/save JSON config)
- [x] T007 [P] Create src/services/camera.py with CameraService implementing ICamera interface (OpenCV VideoCapture for USB/RTSP)
- [x] T008 Create src/models/detector.py with YOLODetector implementing IDetector interface (Ultralytics YOLO wrapper)

**Checkpoint**: 기반 컴포넌트 완료 - 사용자 스토리 구현 시작 가능

---

## Phase 3: User Story 1 - Real-time Defect Monitoring (Priority: P1) 🎯 MVP

**Goal**: 실시간 카메라 피드에서 thread/needle 불량을 탐지하고 화면에 바운딩 박스로 표시

**Independent Test**: 카메라 연결 → 시스템 실행 → 알려진 불량 샘플 제시 → 탐지 정확도 및 시각적 피드백 확인

### Implementation for User Story 1

- [x] T009 [US1] Create src/services/detection.py with DetectionPipeline (camera + detector integration, frame processing loop)
- [x] T010 [US1] Create src/ui/video_widget.py with VideoWidget (QWidget for displaying frames with bounding box overlays)
- [x] T011 [US1] Create src/ui/main_window.py with MainWindow (main application window layout, Start/Stop buttons)
- [x] T012 [US1] Implement detection overlay drawing in src/ui/video_widget.py (bounding boxes, defect type labels, confidence scores)
- [x] T013 [US1] Create src/main.py application entry point (QApplication setup, model loading, camera initialization)
- [x] T014 [US1] Implement QThread worker in src/services/detection.py for non-blocking camera capture and inference
- [x] T015 [US1] Add camera disconnect handling and error display in src/ui/main_window.py
- [x] T016 [US1] Add model load error handling and startup validation in src/main.py

**Checkpoint**: User Story 1 완료 - 실시간 불량 탐지 및 시각적 표시 기능 동작

---

## Phase 4: User Story 2 - Defect Alert Notification (Priority: P2)

**Goal**: 불량 탐지 시 시각적/청각적 알림 제공

**Independent Test**: 불량 탐지 트리거 → 시각적 알림(화면 인디케이터) + 청각적 알림(사운드) 확인

### Implementation for User Story 2

- [x] T017 [US2] Create src/services/alert.py with AlertService implementing IAlertService (visual + audio alerts)
- [x] T018 [US2] Implement audio alert using winsound.PlaySound in src/services/alert.py
- [x] T019 [US2] Add visual alert indicator widget in src/ui/main_window.py (flashing/color change on detection)
- [x] T020 [US2] Integrate AlertService with DetectionPipeline in src/services/detection.py (trigger on detection above threshold)
- [x] T021 [US2] Add alert dismiss button and handler in src/ui/main_window.py
- [x] T022 [US2] Add sound enable/disable toggle in UI and connect to AlertService

**Checkpoint**: User Story 2 완료 - 불량 탐지 시 알림 기능 동작

---

## Phase 5: User Story 3 - Detection Statistics Display (Priority: P3)

**Goal**: 모니터링 세션 동안 탐지 통계 실시간 표시

**Independent Test**: 탐지 세션 실행 → 통계 패널에서 카운트 및 비율 정확히 업데이트되는지 확인

### Implementation for User Story 3

- [x] T023 [US3] Create src/services/statistics.py with StatisticsService implementing IStatisticsService (session tracking, defect counting)
- [x] T024 [US3] Create src/ui/stats_panel.py with StatsPanel widget (total defects, thread count, needle count, frame count display)
- [x] T025 [US3] Integrate StatsPanel into MainWindow layout in src/ui/main_window.py
- [x] T026 [US3] Connect StatisticsService to DetectionPipeline for automatic recording in src/services/detection.py
- [x] T027 [US3] Implement session start/end logic with final statistics display in src/ui/main_window.py
- [x] T028 [US3] Add real-time statistics update via PyQt signals in src/services/statistics.py

**Checkpoint**: User Story 3 완료 - 모든 주요 기능 동작

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: 전체 시스템 개선 및 마무리

- [x] T029 [P] Create src/ui/settings_dialog.py with SettingsDialog (camera source selection, confidence threshold adjustment)
- [x] T030 [P] Add settings menu/button to MainWindow and connect to SettingsDialog
- [x] T031 Implement settings persistence (save to config.json on change) in src/ui/settings_dialog.py
- [x] T032 [P] Create tests/conftest.py with pytest fixtures (mock camera, mock detector)
- [x] T033 [P] Create tests/unit/test_detector.py with basic detector tests
- [x] T034 [P] Create tests/unit/test_camera.py with camera service tests
- [x] T035 [P] Create tests/unit/test_statistics.py with statistics service tests
- [x] T036 Run quickstart.md validation and verify all setup steps work
- [x] T037 Code cleanup and final review

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: 의존성 없음 - 즉시 시작 가능
- **Foundational (Phase 2)**: Setup 완료 후 시작 - 모든 사용자 스토리 차단
- **User Stories (Phase 3-5)**: Foundational 완료 후 시작
  - 우선순위 순서 권장 (P1 → P2 → P3)
  - 병렬 진행 가능 (팀 상황에 따라)
- **Polish (Phase 6)**: 원하는 사용자 스토리 완료 후 시작

### User Story Dependencies

- **User Story 1 (P1)**: Foundational 완료 후 시작 - 다른 스토리에 의존하지 않음
- **User Story 2 (P2)**: Foundational 완료 후 시작 - US1의 DetectionPipeline과 통합하지만 독립적으로 테스트 가능
- **User Story 3 (P3)**: Foundational 완료 후 시작 - US1의 DetectionPipeline과 통합하지만 독립적으로 테스트 가능

### Within Each User Story

- 모델/서비스 → UI 컴포넌트 → 통합 순서
- 핵심 구현 → 에러 처리 순서
- 스토리 완료 후 다음 우선순위로 이동

### Parallel Opportunities

- Phase 1: T003, T004 병렬 실행 가능
- Phase 2: T006, T007 병렬 실행 가능
- Phase 6: T029, T030 및 모든 테스트 태스크 (T032-T035) 병렬 실행 가능

---

## Parallel Example: Foundational Phase

```bash
# 의존성 없는 서비스들을 동시에 구현:
Task: "Create src/utils/config.py with ConfigService"
Task: "Create src/services/camera.py with CameraService"
```

## Parallel Example: Polish Phase

```bash
# 테스트 파일들을 동시에 작성:
Task: "Create tests/unit/test_detector.py"
Task: "Create tests/unit/test_camera.py"
Task: "Create tests/unit/test_statistics.py"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Phase 1: Setup 완료
2. Phase 2: Foundational 완료 (CRITICAL)
3. Phase 3: User Story 1 완료
4. **STOP and VALIDATE**: 카메라 연결, 불량 탐지, 바운딩 박스 표시 확인
5. MVP 데모 가능

### Incremental Delivery

1. Setup + Foundational → 기반 완료
2. User Story 1 → 독립 테스트 → 데모 (MVP!)
3. User Story 2 → 독립 테스트 → 데모 (알림 기능 추가)
4. User Story 3 → 독립 테스트 → 데모 (통계 기능 추가)
5. 각 스토리가 이전 스토리를 손상시키지 않고 가치 추가

---

## Notes

- [P] 태스크 = 다른 파일, 의존성 없음 → 병렬 실행 가능
- [Story] 라벨 = 추적성을 위해 특정 사용자 스토리에 매핑
- 각 사용자 스토리는 독립적으로 완료 및 테스트 가능해야 함
- 각 태스크 또는 논리적 그룹 완료 후 커밋 권장
- 체크포인트에서 스토리 독립적으로 검증 가능
- 회피: 모호한 태스크, 동일 파일 충돌, 독립성을 해치는 스토리 간 의존성
