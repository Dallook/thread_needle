# Feature Specification: Real-time Defect Detection System

**Feature Branch**: `001-realtime-defect-detection`
**Created**: 2026-02-04
**Status**: Draft
**Input**: User description: "기존 모델(best.pt)을 사용할것. 실시간으로 카메라를 활용해 불량(thread, needle)을 탐지해야함."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Real-time Defect Monitoring (Priority: P1)

As a quality control operator, I want to view a live camera feed with automatic defect detection so that I can immediately identify products with thread or needle defects during the production process.

**Why this priority**: This is the core functionality that enables real-time quality control. Without live monitoring and detection, the system cannot fulfill its primary purpose of catching defects as they occur.

**Independent Test**: Can be fully tested by connecting a camera, running the detection system, and presenting sample products with known defects to verify detection accuracy and visual feedback.

**Acceptance Scenarios**:

1. **Given** the system is running and camera is connected, **When** a product with a thread defect passes in front of the camera, **Then** the system visually highlights the defect on the live feed and displays "thread" as the defect type
2. **Given** the system is running and camera is connected, **When** a product with a needle defect passes in front of the camera, **Then** the system visually highlights the defect on the live feed and displays "needle" as the defect type
3. **Given** the system is running and camera is connected, **When** a product without defects passes in front of the camera, **Then** no defect indicators are shown on the live feed

---

### User Story 2 - Defect Alert Notification (Priority: P2)

As a quality control operator, I want to receive clear visual and audible alerts when a defect is detected so that I can take immediate action even when not directly looking at the screen.

**Why this priority**: Alerts ensure that defects are not missed during momentary distractions, improving overall detection effectiveness.

**Independent Test**: Can be tested by triggering a defect detection and verifying that both visual (screen flash/indicator) and audible alerts are triggered.

**Acceptance Scenarios**:

1. **Given** a defect is detected, **When** the detection confidence is above the threshold, **Then** a visual alert is displayed prominently on screen
2. **Given** a defect is detected, **When** the detection confidence is above the threshold, **Then** an audible alert sound is played
3. **Given** the operator acknowledges an alert, **When** they click the dismiss button, **Then** the alert clears and the system continues monitoring

---

### User Story 3 - Detection Statistics Display (Priority: P3)

As a quality control supervisor, I want to see running statistics of detected defects during a monitoring session so that I can assess overall quality trends.

**Why this priority**: Statistics provide operational insights but are not essential for the core defect detection functionality.

**Independent Test**: Can be tested by running a detection session and verifying that counts and rates are displayed and updated correctly.

**Acceptance Scenarios**:

1. **Given** the system is running, **When** defects are detected over time, **Then** the system displays a count of total defects detected in the current session
2. **Given** the system is running, **When** viewing the statistics panel, **Then** I can see breakdown by defect type (thread vs needle)
3. **Given** the system has been running, **When** the session ends, **Then** the final statistics are preserved for review

---

### Edge Cases

- What happens when the camera connection is lost during monitoring?
  - System displays a clear "Camera Disconnected" warning and pauses detection until reconnected
- What happens when lighting conditions change significantly?
  - System continues detection using the trained model; detection accuracy may vary based on model training
- What happens when multiple defects appear in a single frame?
  - System detects and highlights all visible defects simultaneously
- What happens when the model file (best.pt) is not found or corrupted?
  - System displays an error message at startup and does not proceed until a valid model is provided

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST load and use the existing detection model (best.pt) for inference
- **FR-002**: System MUST capture and display real-time video feed from a connected camera
- **FR-002a**: System MUST support both USB webcams and IP cameras (RTSP streams) as video sources
- **FR-002b**: System MUST allow user to select camera source (USB device or IP address/URL)
- **FR-003**: System MUST perform defect detection on each video frame in real-time
- **FR-004**: System MUST detect and classify two types of defects: "thread" and "needle"
- **FR-005**: System MUST visually highlight detected defects on the live video feed with bounding boxes
- **FR-006**: System MUST display the defect type label alongside each detected defect
- **FR-007**: System MUST display detection confidence score for each detected defect
- **FR-008**: System MUST provide visual alert (screen indicator) when defect is detected
- **FR-009**: System MUST provide audible alert (sound notification) when defect is detected
- **FR-010**: System MUST allow operator to acknowledge/dismiss alerts
- **FR-011**: System MUST maintain count of detected defects during the monitoring session
- **FR-012**: System MUST display defect counts separated by defect type (thread, needle)
- **FR-013**: System MUST provide a way to start and stop the monitoring session
- **FR-014**: System MUST display clear error messages when camera is disconnected or model cannot be loaded
- **FR-015**: System MUST allow configuration of detection confidence threshold with a default value of 50%
- **FR-016**: System MUST NOT persist detection logs in this version (real-time display only; log storage deferred for future model retraining phase)

### Key Entities

- **Defect Detection**: Represents a single instance of detected defect with type (thread/needle), confidence score, location (bounding box coordinates), and timestamp
- **Monitoring Session**: Represents a period of active monitoring with start time, end time, and aggregated detection statistics
- **Camera Feed**: The live video input source providing frames for analysis

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Operators can view the live camera feed with defect detection overlays within 3 seconds of starting the system
- **SC-002**: Detected defects are highlighted on screen within 500 milliseconds of appearing in the camera view
- **SC-003**: System achieves at least 15 frames per second during real-time monitoring for smooth visual feedback
- **SC-004**: Operators receive both visual and audible alerts within 1 second of defect detection
- **SC-005**: Defect count statistics are accurately updated within 1 second of each detection
- **SC-006**: System correctly loads and uses the existing trained model (best.pt) without modification
- **SC-007**: 95% of operators can successfully start monitoring and identify a defect within 2 minutes of first use

## Clarifications

### Session 2026-02-04

- Q: 불량 탐지 기록을 저장해야 합니까? → A: 현재는 저장하지 않음 (실시간 표시만). 추후 로그 저장 기능 추가 예정 (추가 학습용)
- Q: 애플리케이션 유형은? → A: Windows 데스크톱 GUI 애플리케이션
- Q: 카메라 유형은? → A: USB 웹캠 및 IP 카메라 모두 지원 (테스트 유연성 확보)
- Q: GPU 사용 여부는? → A: NVIDIA GPU 사용 (CUDA)
- Q: 카메라 해상도 요구사항은? → A: 720p (1280x720) HD 해상도

## Assumptions

- The existing model (best.pt) is a trained YOLO or similar object detection model compatible with standard inference frameworks
- The model is already trained to detect "thread" and "needle" defect classes
- System supports both USB webcams and IP cameras (RTSP streams) for video capture
- Camera resolution requirement: 720p (1280x720) HD minimum for reliable defect detection
- The system will run on a Windows workstation with NVIDIA GPU (CUDA-enabled) for real-time inference
- The application will be a Windows desktop GUI application with graphical user interface
- Default confidence threshold of 50% will be used unless user specifies otherwise (higher sensitivity to catch more potential defects)
- Monitoring sessions are single-user operations (one operator per station)
